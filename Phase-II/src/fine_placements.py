"""CP2b. Regenerate usable fixed ellipsoid presentations without interpolation.
The active hull vertex screen samples uniform approach angles at 0.025 deg.
For accepted candidates an upper bound on the nearest unsampled normal chord
is smaller than the required pitch slack, including 0 and 72 deg. This covers
all ownership regions meeting the slack requirement, not arbitrary contacts.
"""
from fine_movements import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import motor_parcel as mp
import os,psutil
KEY=['index','az','axis','kg','ratio']
COLUMNS=KEY+['vid','stage']
FQ=FINE/'contacts'
def pack(i):return FQ/f'p{i:04d}.npz'
def encode(p,h):return int(p)*100+h
def decode(v):
    p=(v+50)//100
    return turnvector(v-100*p,p)
def init():
    if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    assert mp.ASPECTS==[.55,.70,1.] and mp.TILTS==[2.] and mp.MASS_GRID==list(range(20,211,10))
    assert np.deg2rad(PEAK/2880/2)<2*np.sin(np.deg2rad(.5))*np.sin(np.deg2rad(2.))
    mp.possibilities.cache_clear();mp.spec0.cache_clear();mp.motion=decode
@lru_cache(maxsize=1)
def config():
    return dict(geometry=sha(FINE/'sweeps.json'),source={k:sha(ROOT/'src'/k) for k in
        ('fine_placements.py','motor_parcel.py','hold.py','shaft_geometry.py','matched.py')},
        aspect=ASPECTS,kg=MASS_GRID,tilt=TILTS)
def save(args):
    entry,sig=args
    i,s,d,j,b=entry
    f=pack(i);source=sha(file(i))
    if f.exists():
        with np.load(f,allow_pickle=False) as z:
            assert str(z['design'])==sig and source==str(z['sweep'])
            return i,0,len(z['attempts']),len(z['placements'])
    v=read_file(file(i))
    assert v['index']==i and v['design']==config()['geometry'] and v['original']==j
    assert [(q['az'],q['axis']) for q in v['actions']]==menu(j)
    rows=[]
    for z in v['actions']:
        phi,h=z['az'],z['axis']
        e=mp.raw_table((i,s,d,b,encode(phi,h),z['stop']))
        e['az']=phi;e['axis']=h
        e[['roof0','roof1','roof2']]=np.broadcast_to(z['self_moment'],(len(e),3))
        rows.append(e)
    g=pd.concat(rows,ignore_index=True)
    k=g[g.stage==4].reset_index(drop=True)
    assert not k.duplicated(KEY+['vid']).any()
    k['pose_index']=k.groupby(KEY,sort=False).stop.rank(method='first').astype('i4')
    assert not k.isna().any().any()
    tmp=f.with_suffix('.tmp')
    with tmp.open('wb') as out:
        np.savez_compressed(out,design=sig,sweep=source,columns=np.asarray(k.columns.to_list()),
              attempts=g[COLUMNS].values.astype('d'),placements=k.values.astype('d'))
    tmp.replace(f)
    return i,1,len(g),len(k)
def read(i,sig):
    with np.load(pack(i),allow_pickle=False) as z:
        assert str(z['design'])==sig and sha(file(i))==str(z['sweep'])
        g=pd.DataFrame(z['placements'],columns=z['columns'].tolist())
        for k in ['index','az','axis','vid','stage','pose_index','delta','kg']:g[k]=g[k].astype('i4')
        assert (g['index']==i).all()
        return g,z['attempts']
def compile_available(require=False,limit=0):
    t0=perf_counter();FQ.mkdir(exist_ok=True,parents=True)
    spec=FQ/'plan.json';params=config()
    if spec.exists():assert get(spec)==params
    else:put(spec,params)
    sig=sha(spec);ready=[v for v in profiles() if file(v[0]).exists()]
    if require:assert len(ready)==len(S)*len(D)
    tasks=ready[:limit] if limit else ready
    print('ready',len(tasks),flush=True)
    if not tasks:return
    a=k=fresh=0
    with ProcessPoolExecutor(max_workers=int(os.environ.get('APEX_JOBS','6')),initializer=init) as pool:
        f=[pool.submit(save,(item,sig)) for item in tasks]
        for j,future in enumerate(as_completed(f)):
            i,f0,n,m=future.result()
            fresh+=f0;a+=n;k+=m
            if j%10==0 or j+1==len(tasks):print(j+1,len(tasks),i,fresh,a,k,round(perf_counter()-t0,2),flush=True)
    if require and not limit:
        structure=[dict(index=i,records=sha(pack(i)),motions=sha(file(i))) for i in range(len(tasks))]
        dump(FQ/'manifest.csv',structure)
        put(FQ/'meta.json',dict(attempts=a,placements=k,design=sig,wall=perf_counter()-t0,fresh=fresh))
def axis_gap(g):
    import skeletal_bvh as sk
    bar=axis()
    x=np.stack([g.x,g.z,1./g.ratio,1./g.ratio,np.full(len(g),.12),g.half],axis=1)
    def object_query(x,dev):
        if dev:
            xo=cp.asarray(x,'f8',order='C');out=cp.empty((len(x),2),'f8')
            sk.kernel(True,1,len(x),bar.device[0],bar.device[1],xo,out,bar.offset)
            return out.get()
        out=np.empty((len(x),2),'f8')
        sk.kernel(False,1,len(x),bar.v,bar.b,x,out,bar.offset)
        return out
    values=object_query(x,True)
    chosen=np.unique(np.linspace(0,len(g)-1,17,dtype=int))
    np.testing.assert_array_equal(values[chosen],object_query(x[chosen],False))
    return values[:,0]*np.minimum(1.,g.ratio.to_numpy())
def verify(i,b,g):
    # A fresh traversal of every triangle in each of the three arm segments.
    from effort_score import tessellated
    h=g.reset_index(drop=True)
    T=forward(b,np.zeros(3))[0][0];O=geom()[0]
    u=np.stack([turnvector(j,k) for j,k in zip(h.axis,h.az)])
    m=Rotation.from_rotvec(u*np.deg2rad(h.stop.values[:,None])).as_matrix()
    tr=m[:,None]@T
    tr[:,:,:,3]+=(O-m@O)[:,None,:]
    tr[:,:,:,3]-=np.c_[h.x,h.x*0.,h.z][:,None,:]
    tr=np.ascontiguousarray(tr/np.c_[h.ratio,np.ones(len(h)),h.ratio][:,None,:,None])
    answer=tessellated(b,tr)
    pick=np.unique(np.linspace(0,len(h)-1,3,dtype=int))
    np.testing.assert_allclose(answer[pick,:2],tessellated(b,tr[pick],False)[:,:2],rtol=1e-12,atol=1e-13)
    err=abs(answer[:,0]-h.half.values).max()
    assert err<1.e-11
    return err
def collect(require=True):
    t=perf_counter();spec=FQ/'plan.json';sig=sha(spec)
    assert get(spec)==config()
    summaries=[];stages=Counter()
    z=[v for v in profiles() if pack(v[0]).exists()]
    if require:assert len(z)==len(S)*len(D)
    a0=pd.read_csv(CA/'reference.csv.gz');a0=a0[a0.pose_index==1]
    with Meter(.7) as meter:
        for k,(i,p,d,j,b) in enumerate(z):
            meter.active=f'p{i}'
            g,a=read(i,sig);stages.update(map(int,a[:,-1]))
            g['axial_gap']=axis_gap(g);accepted=g[g.axial_gap>1.e-4]
            h=accepted[accepted.pose_index==1].copy()
            assert len(h) and not h.duplicated(KEY).any()
            assert not accepted[accepted.pose_index>1].pitch_margin.gt(0.).any()
            err=verify(i,b,h);res=0.
            h['original']=j;old=0
            if j>=0:
                b0=a0[a0['index']==j].sort_values(KEY[2:])
                g0=h[(h.az==320)&h.axis.isin(ANGLES)].sort_values(KEY[2:])
                columns=[v for v in g0 if v in a0 and v!='index']
                assert len(b0)==len(g0);old=len(b0)
                res=abs(g0[columns].values-b0[columns].values).max()
                assert res<2.e-10,res
            summaries.append(dict(index=i,attempts=len(a),placed=len(g),selected=len(h),pitch=int((h.pitch_margin>0.).sum()),
                    original=old,legacy=res,distance=err,min_gap=g.axial_gap.min(),sha=sha(pack(i))))
            if k%20==0 or k+1==len(z):print('verified',k+1,len(z),len(h),err,res,round(perf_counter()-t,2),flush=True)
            if require:
                with (FQ/f'r{i:04d}.tmp').open('wb') as fp:
                    np.savez_compressed(fp,values=h.values.astype('d'),columns=np.array(h.columns.to_list()),sha=summaries[-1]['sha'])
                (FQ/f'r{i:04d}.tmp').replace(FQ/f'r{i:04d}.npz')
    a=pd.DataFrame(summaries)
    if require:
        assert a.original.sum()==len(a0)
        dump(FQ/'verify.csv',summaries)
        if meter.records:dump(FQ/'verify_device.csv',meter.records)
        put(FQ/'verify.json',dict(stages=dict(stages),sum=a.iloc[:,1:6].sum().to_dict(),device=meter.stats(),
              distance=a.distance.max(),legacy=a.legacy.max(),gap=a.min_gap.min(),wall=perf_counter()-t))
    print(dict(stages),a.iloc[:,1:6].sum().to_dict())
if __name__=='__main__':
    preview='preview' in sys.argv
    compile_available(not preview)
    collect(not preview)
