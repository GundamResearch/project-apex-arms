"""Three distinct lumina and two septa, normalized to the actual metatarsal sample area.
A medium-resolution model of a cross-section, not a volumetric reconstruction."""
from trichannel_loads import *
import medulla as md
import cupy as cp
from scipy.stats import qmc
import moocore,hashlib,functools
SEEDS=[758881,758882,758883,758884]
FIELDS=['pixels','x','y','pitch','lower_wall','width','depth','corner','span','centroid_max',
        'smallest_area_ratio','post','ant','sxx_inv','sxy_inv','syy_inv','eligible','inv_area','initial_MPa','full_MPa']
PAPER=ROOT/'docs/三腔跖段.md'
def propose(seed,n=18):
    x=qmc.Sobol(8,scramble=True,seed=seed).random_base2(n)
    x[:,0]=.47+.42*x[:,0]
    x[:,1]=np.deg2rad(18.+50.*x[:,1])
    x[:,2]=np.floor(3*x[:,2])
    x[:,3]=.185+.19*x[:,3]
    x[:,4:6]=4.9+3.7*x[:,4:6]
    x[:,6]=-(6.5+8.*x[:,6])
    x[:,7]=(6.5+8.*x[:,7])
    return x
def raster(v):
    ab,a,p,t,w1,w2,u1,u2=v
    y,x=np.mgrid[-45:46,-45:46]
    g=np.cos(a);s=np.sin(a)
    u=x*g-y*s;z=x*s+y*g
    exponent=int(p)+2
    norm=(abs(u)/34)**exponent+(abs(z)/(34*ab))**exponent
    out=norm<=1.
    inside=norm<(1.-t)**exponent
    open1=(u<u1-.5*w1)
    open2=((u>u1+.5*w1)&(u<u2-.5*w2))
    open3=u>u2+.5*w2
    holes=[inside&h for h in (open1,open2,open3)]
    m=out&~np.logical_or.reduce(holes)
    return m,out,holes
def measures(m,holes,ds):
    y,x=np.where(m)
    c=np.array([x.mean(),y.mean()])
    u=[]
    for h in holes:
        i,j=np.where(h)
        u.extend([*(ds*(np.array([j.mean(),i.mean()])-c)),h.sum()*ds**2])
    return np.array(u),c
def targets():
    q,g,v,d=md.lattice(2)
    t=measures(q,v,d)[0].reshape(3,3)
    # The raster identifies holes in increasing y. Our parametric split runs from low x to high x.
    t=t[np.argsort(t[:,0])]
    assert np.all(np.diff(t[:,1])<0.)
    return np.r_[t.ravel(),rb.orig[2]['corner_radius']]
def constants(a):
    return [cp.asarray(np.ascontiguousarray(v)) for v in [a['P'],a['N'],targets(),a['original'],a['loads']]]
@functools.lru_cache(None)
def kernels():
    raw=(ROOT/'src/trichannel.cu').read_text('ascii')
    mod=cp.RawModule(code=raw,options=('--std=c++17',))
    return mod.get_function('analyse'),mod.get_function('stress')
def block(x,k):
    p,n,d,early,late=k
    shape_fn,eval_fn=kernels()
    u=cp.asarray(x);meta=cp.empty((len(x),18),'f8');ends=cp.empty((len(x),91,2),'i2')
    shape_fn((len(x),),(128,),(u,p,n,np.int32(len(p)),np.int32(len(n)),d,meta,ends))
    ix=cp.flatnonzero(meta[:,16]).astype('i4')
    high=cp.full((len(x),2),cp.nan)
    if len(ix):
        val=cp.empty(len(ix),'f8')
        for j,v in enumerate((early,late)):
            eval_fn((len(ix),),(128,),(ix,meta,ends,v,np.int32(len(v)),val))
            high[ix,j]=val
    t=cp.column_stack([meta,high]).get()
    assert np.isfinite(t[:,:18]).all() and np.isfinite(t[t[:,16]>0]).all()
    return t
def verify(v,row,a,extra=False):
    m,solid,voids=raster(v)
    assert md.label(m)[1]==1 and md.label(~m)[1]==4 and np.array_equal(md.fill(m),solid)
    assert all(md.label(h)[1]==1 for h in voids)
    d=np.sqrt(rb.AREAS[2]/m.sum())
    obs,c=measures(m,voids,d)
    assert abs(m.sum()-row[0])<.5 and abs(d-row[3])<1.e-10
    xy=(np.argwhere(m)[:,::-1]-c)*d
    stats=obs.reshape(-1,3);orig=targets()[:-1].reshape(-1,3)
    centroid=np.linalg.norm((stats-orig)[:,:2],axis=1).max()
    area=(stats[:,2]/orig[:,2]).min()
    breadth=rb.breadth(xy,d,d)
    ratio=max(breadth[i]/rb.orig[2][k] for i,k in enumerate(['width','depth','corner_radius']))
    assert max(abs(row[9]-centroid),abs(row[10]-area),abs(row[8]-ratio))<1.e-10
    walls=md.distances(md.web([~solid]+voids),np.array([[d,d]]))[0]
    assert walls.min()>=row[4]-1.e-10>=.015-1.e-10
    # Form and solve full 3x3 Gram matrix; no reuse of row endpoints or inverse in device code.
    G=np.c_[np.ones(len(xy)),xy[:,1],-xy[:,0]]
    ids=np.arange(len(G)) if extra else ConvexHull(xy).vertices
    B=np.linalg.solve(G.T@G*d*d,G[ids].T)
    errors=[]
    for j,L in enumerate([a['original'],a['loads']]):
        z=max(abs(L[t:t+256]@B).max() for t in range(0,len(L),256))*1.e-6
        e=abs(z-row[18+j])
        assert e<1.e-7,(e,z,row[18+j])
        errors.append(e)
    points=np.vstack((a['P'],a['N']))
    dist=pa.sd((m,np.array([d,d]),c+.5),points).min()
    assert dist>=min(row[11:13])-1.e-10
    return dict(area_m2=d*d*m.sum(),exact_web_mm=walls.min()*1e3,web_min_bound_mm=row[4]*1e3,
       min_margin_projection_mm=min(row[11:13])*1.e3,centroid_max_mm=1000*centroid,span=ratio,
       early_MPa=row[18],full_MPa=row[19],cpu_error_MPa=max(errors),minimum_lumen_area_ratio=area,mask_hash=hashlib.sha256(m.tobytes()).hexdigest())
def pilot():
    z=np.load(TC/'training.npz')
    x=propose(SEEDS[0],14)
    y=block(x,constants(z));go=y[:,16]>0
    print('pilot',len(y),sum(go),np.round(np.percentile(y[:,[4,8,9,10,11,12]],[25,50,75],axis=0),4),flush=True)
    if go.any():
        for i in np.flatnonzero(go)[:3]:print(verify(x[i],y[i],z))
        print('min',y[go,18:].min(0))
def sample():
    t=time.perf_counter();z=np.load(TC/'training.npz')
    v=dict(n=1<<18,seeds=SEEDS,vars=8,load=sha(TC/'training.npz'),protocol=sha(PAPER),
        roles=['early','complete','span_115','span_1225','buffer10','centroid18'])
    writej(TC/'protocol.json',v);checkpoint('tc_lock',sha=sha(TC/'protocol.json'))
    a=constants(z);panels=[];checks=[]
    with Meter('tc_shapes',.10) as m:
        for seed in SEEDS:
            m.stage='sample_'+str(seed)
            G=propose(seed);R=[]
            for j in range(0,len(G),8192):R.append(block(G[j:j+8192],a))
            u=np.vstack(R);go=np.flatnonzero(u[:,16]>0.)
            assert len(go)
            coll=u[go]
            J=np.c_[coll[:,18],coll[:,19],coll[:,8],coll[:,9],-coll[:,4],-np.min(coll[:,11:13],axis=1)]
            front=moocore.is_nondominated(J,maximise=False,keep_weakly=False)
            np.savez_compressed(TC/('candidates_'+str(seed)+'.npz'),index=go,genes=G[go],output=coll,columns=FIELDS,front=front)
            print(seed,len(go),front.sum(),'min',coll[:,18:].min(0),'eligible',len(go)/len(G),flush=True)
            for i in np.random.default_rng(seed+13).choice(go,12,replace=False):
                k=verify(G[i],u[i],z);checks.append(dict(seed=seed,index=i,**k))
            panels.append((go,G[go],coll))
            checkpoint('tc_seed',seed=seed,eligible=len(go),front=front.sum())
        m.stage='verify'
        metrics=np.vstack([k[-1] for k in panels]);genes=np.vstack([k[1] for k in panels])
        seeds=np.concatenate([np.repeat(seed,len(g[0])) for seed,g in zip(SEEDS,panels)])
        indexes=np.concatenate([k[0] for k in panels])
        span,cmax=metrics[:,8],metrics[:,9];buffer=metrics[:,11:13].min(1)
        condition=[np.ones(len(span),bool)]*2+[span<=1.15,span<=1.225,buffer>=.010,cmax<=.018]
        short=[];has=set();patterns={};extra=[]
        for j,(role,mask) in enumerate(zip(v['roles'],condition)):
            if not mask.any():continue
            tmin=18 if j==0 else 19;ids=np.flatnonzero(mask)
            i=ids[np.lexsort((ids,metrics[ids,8],metrics[ids,tmin]))[0]]
            h=verify(genes[i],metrics[i],z,True)
            if h['mask_hash'] in has:continue
            name='TC'+str(j+1)
            has.add(h['mask_hash'])
            short.append(dict(code=name,role=role,seed=int(seeds[i]),index=int(indexes[i]),matches=len(ids),**h))
            shape,_,_=raster(genes[i])
            patterns[name]=dict(rows=rb.rows_mask(shape),pixel_m=metrics[i,3],mirror=True)
            extra.append(dict(code=name,cells=shape.sum(),hull_points=len(z['loads']),lumen_count=3))
    table(TC/'winners.csv',short);table(TC/'shape_checks.csv',checks)
    writej(TC/'patterns.json',patterns)
    out=dict(n=4*len(G),eligible=len(metrics),selected=len(short),max_error_MPa=max(q['cpu_error_MPa'] for q in checks+short),
        confirmations=len(checks),seconds=time.perf_counter()-t,signature=sha(TC/'patterns.json'))
    writej(TC/'search.json',out);checkpoint('trichannel_search',**out);print(out,short)
if __name__=='__main__':pilot() if '--pilot' in sys.argv else sample()
