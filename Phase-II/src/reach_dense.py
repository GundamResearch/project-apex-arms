"""High-resolution, row-compressed forward grids for ecological re-use.

The grid has 1087347921 potential contact sites per reconstruction. This number
counts contact sites, not poses or animals. Check actual totals from len(axis).
"""
from reach_cuda import *
from scipy.ndimage import map_coordinates
from functools import lru_cache
from zipfile import ZipFile,ZIP_DEFLATED
FINE=[np.linspace(v[0],v[-1],2*len(v)-1) for v in DEF_GRID]
STEPS=np.array([.05,.05,.02,.02,.02])
G0=np.array([g[0] for g in FINE])
DIMS=tuple(len(g) for g in FINE)
assert all(np.max(abs(np.diff(g)-u))<1e-12 for g,u in zip(FINE,STEPS))
def path(name):return FIELDS/(name+'_fine.npz')
def resolution(r):
    return 2*int(np.ceil(30*r))+1,2*int(np.ceil(33*r))+1,2*int(np.ceil(14*r))+1
def compact(field):
    # only store leftmost to rightmost nonzero x at a given L,R,Z,B
    flat=np.rint(field.reshape(-1,field.shape[-1])*65535).astype(np.uint16)
    mask=flat>0
    start=mask.argmax(1)
    end=np.where(mask.any(1),mask.shape[1]-mask[:,::-1].argmax(1),0)
    addr=np.cumsum(end-start,dtype=np.int64)
    ix=np.arange(mask.shape[1])
    vals=flat[(ix[None,:]>=start[:,None])&(ix[None,:]<end[:,None])]
    assert vals.size==addr[-1]
    return np.stack((addr-end,start,end),1).astype(np.int32),vals
def stream(name):
    stat=[];values=[];indices=[];N=0
    overlaps=[];target_factors=(.5,.8,1.,1.3,1.5,2.,2.5)
    with Meter(.30) as log:
        now=time.perf_counter()
        for j,r in enumerate(FINE[1]):
            res=resolution(r)
            a=angles(r,res,name)
            log.active='forward'
            t=time.perf_counter()
            # Limit each kernel launch to short chunks on an interactive PC.
            layers=[]
            for L in np.array_split(FINE[0],6):
                u,_=calc(name,r,L,res,grid=FINE,theta=a)
                layers.append(u)
            execs=time.perf_counter()-t
            log.active='reduce'
            v=np.concatenate(layers,axis=0)
            del layers
            ind,val=compact(v);ind[:,0]+=N;N+=len(val)
            values.append(val);indices.append(ind)
            for i,l in enumerate(FINE[0]):
                if l not in target_factors:continue
                k=i+10
                if k>=len(v):continue
                u=v[i];w=v[k]
                g=np.minimum(u,w).sum(dtype=float)
                e=u.sum(dtype=float);f=w.sum(dtype=float)
                overlaps.append(dict(name=name,L0=l,L1=FINE[0][k],R=r,vol0=e*.02**3,vol1=f*.02**3,ratio=f/e,
                    lost=1-g/e,gained=1-g/f,no_long_contact=float(np.mean(w[u>.2]<=0)),threshold_02=float(np.mean(w[u>.2]<=.2))))
            stat.append(dict(j=j,L=len(FINE[0]),R=r,S=res[0],E=res[1],W=res[2],poses=len(a)*len(FINE[0]),
                    queries=v.size,positive=int(np.count_nonzero(v)),compressed_values=len(val),wall_forward=execs,wall=time.perf_counter()-t))
            if j%4==0:print(name,j,round(r,2),len(a),round(execs,3),N,round(time.perf_counter()-now,2),flush=True)
        log.active='compress'
        assert N<2**31
        offsets=np.stack(indices).reshape(DIMS[1],DIMS[0],DIMS[2],DIMS[3],3).transpose(1,0,2,3,4).copy()
        p=path(name)
        with ZipFile(p.with_suffix('.part'),mode='w',compression=ZIP_DEFLATED,compresslevel=2) as z:
            for key,q in [('rows',offsets),('values',np.concatenate(values))]:
                with z.open(key+'.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,q,allow_pickle=False)
        p.with_suffix('.part').replace(p)
    if log.records:dump(FIELDS/(name+'_device.csv'),log.records)
    dump(FIELDS/(name+'_resolution.csv'),stat)
    dump(FIELDS/(name+'_overlap.csv'),overlaps)
    info=dict(name=name,bytes=p.stat().st_size,checksum=sha(p),pose_count=sum(v['poses'] for v in stat),
        query_count=sum(v['queries'] for v in stat),clock_all=log.duration,sm_monitor=log.stats(),forward=log.stats('forward'),
        transfer_and_kernel_s=sum(v['wall_forward'] for v in stat),device=model(),stored_values=N)
    put(FIELDS/(name+'_fine.json'),info)
    print('done',name,{k:info[k] for k in ['bytes','pose_count','query_count','clock_all','transfer_and_kernel_s']},flush=True)
@lru_cache(maxsize=4)
def arrays(name):
    with np.load(path(name)) as z:return z['rows'],z['values']
def sample(name,v,aligned=True):
    """Use translation of local landmarks with length for each bracketing row.
    Preserves exact on-grid values. Outside the target box the return is zero.
    """
    x=np.asarray(v,dtype='d').reshape(-1,5)
    rows,val=arrays(name)
    corr=x.copy()
    result=np.zeros(len(x))
    def ind(v,s):
        u=(v-G0[s])/STEPS[s];k=np.clip(np.floor(u).astype(int),0,DIMS[s]-2)
        return k,u-k
    i,r=ind(x[:,0],0);j,t=ind(x[:,1],1)
    active=np.all((x>=G0-1e-9)&(x<=np.array([v[-1] for v in FINE])+1e-9),1)
    for l in range(2):
        a=i+l
        y=x.copy()
        if aligned:
            mult=FINE[0][a]/x[:,0]
            y[:,2:]=x[:,2:]*mult[:,None]
            y[:,3]+=(1-mult)*.400676
            # Fall back to world coordinates for a query whose bracketing
            # length would otherwise displace its site beyond a grid edge.
            edge=(y[:,2:]<G0[2:])|(y[:,2:]>np.array([v[-1] for v in FINE[2:]]))
            y[:,2:]=np.where(edge,x[:,2:],y[:,2:])
        k,u=ind(y[:,2],2);b,f=ind(y[:,3],3);s,h=ind(y[:,4],4)
        o=r if l else (1-r)
        ok=(u>=-1e-8)&(u<=1+1e-8)&(f>=-1e-8)&(f<=1+1e-8)&(h>=-1e-8)&(h<=1+1e-8)&active
        for m in range(8):
            b0,b1,b2=[(m>>d)&1 for d in (0,1,2)]
            q=o*(t if b0 else 1-t)*(u if b1 else 1-u)*(f if b2 else 1-f)
            address,first,after=rows[a,j+b0,k+b1,b+b2].T
            for last in (0,1):
                p=s+last
                mask=(p>=first)&(p<after)&ok
                w=q*(h if last else (1-h))
                result[mask]+=w[mask]*val[(p+address)[mask]]
    return np.clip(result/65535,0.,1.)
def check(name):
    from scipy.stats import qmc
    seed=934822
    s=qmc.Sobol(d=3,scramble=True,seed=seed).random_base2(6)
    rng=np.random.default_rng(8357203)
    rec=[]
    # Paired comparisons. All grids see the same targets and angular benchmarks.
    for i,(qu,qv,other) in enumerate(s):
        L=.55+qu*1.74;R=.46+qv*1.49
        res=resolution(R)
        _,u=calc(name,R,L,res,wide=True,return_pose=True,only_pose=True)
        t=u[0][u[0,:,3]>0]
        if not len(t):raise ValueError('no poses')
        sites=t[rng.integers(0,len(t),48),:3]+rng.uniform(-1.1,1.1,(48,3))*WINDOW
        sites=np.concatenate((sites,rng.uniform([0,.04,-.4],[2.16,1.48,1.6],(48,3))))
        ok=np.all((sites>=[0,.04,-.4])&(sites<=[2.16,1.48,1.6]),1)
        ids=np.flatnonzero(ok);sites=sites[ids]
        target=np.column_stack([np.tile([L,R],(len(sites),1)),sites[:,::-1]])
        d=at(name,target)
        fine=sample(name,target,False);a=sample(name,target,True)
        # Tighten bounds of direct search using a tree over targets rather than over poses.
        exact=np.zeros(len(target))
        for k,w in enumerate(sites):
            j=(abs(t[:,0]-w[0])<WINDOW[0])&(abs(t[:,1]-w[1])<WINDOW[1])&(abs(t[:,2]-w[2])<WINDOW[2])
            if not j.any():continue
            e=t[j]
            exact[k]=np.max(np.maximum(0,1-np.sum(((e[:,:3]-w)/WINDOW)**2,axis=1))**2*e[:,3])
        rec.extend([dict(i=i,L=L,R=R,x=s[0],b=s[1],h=s[2],near=int(j<48),exact=e,coarse=v,fine=f,aligned=w) for j,s,e,v,f,w in zip(ids,sites,exact,d,fine,a)])
    rows=[]
    for typ in ('coarse','fine','aligned'):
        for near in (0,1):
            r=[b for b in rec if b['near']==near]
            e=np.abs([b['exact']-b[typ] for b in r])
            rows.append(dict(name=name,method=typ,near=near,n=len(r),mae=np.mean(e),q95=np.quantile(e,.95),q99=np.quantile(e,.99),maximum=max(e)))
    dump(FIELDS/(name+'_offgrid.csv'),rec)
    dump(FIELDS/(name+'_errors.csv'),rows)
    print(rows[-1],flush=True)
if __name__=='__main__':
    for n in TYPE:
        if not path(n).exists() or not (FIELDS/(n+'_fine.json')).exists():stream(n)
    for n in TYPE:
        if not (FIELDS/(n+'_errors.csv')).exists():check(n)