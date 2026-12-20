"""BF. Static volume lookup. Disk indexed by L, H, b, X, ROM (ROM contiguous)."""
from volume import *
from scipy.ndimage import map_coordinates
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
ORDER=[0,2,3,4,1]
SIZES=tuple(DIMS[k] for k in ORDER)
def audit(case,z):
    m,a,c=centres(case)
    ds=[];q0=z[10,...,6]
    assert L[10]==1 and R[6]==1
    relevant=q0>13107
    for i,l in enumerate(L):
        for j,r in enumerate(R):
            v=z[i,...,j]
            assert (v[~a]==0).all()
            f0=v[relevant]
            ds.append(dict(case=case,L=l,R=r,mean=v.mean()/65535,peak=v.max()/65535,accessible=np.sum(v>0),strong=np.sum(v>13107),
                total=v.size,hull_ok=a.sum(),n0=f0.size,lost=np.sum(f0==0),lost_below=np.sum(f0<=13107)))
    pd.DataFrame(ds).to_csv(BF/(case+'_overlap.csv'),index=False)
def create(case,log):
    f=path(case);meta=f.with_suffix('.json')
    if f.exists() and meta.exists():
        assert sha(f)==get(meta)['sha256'];return
    start=perf_counter()
    name=CONFIG[case][0]
    ang,k=tiered(name);xyz,valid,cutoff=centres(case)
    inds=np.flatnonzero(valid.ravel());cent=xyz[valid]
    z=np.zeros(SIZES,dtype='u2')
    checks=[];stat=[]
    for i,l in enumerate(L):
        log.active=case+'_prepare'
        t=perf_counter();tab=pack(name,l,ang,k)
        mask=filter_sites(case,tab,cent)
        u=cent[mask]
        prep=perf_counter()-t
        sync()
        log.active=case+'_cuda';t=perf_counter();y=accelerated(tab,case,l,u);sync();runtime=perf_counter()-t
        log.active=case+'_quantize'
        assert np.isfinite(y).all() and np.min(y)>=0 and np.max(y)<=1.000001 and np.min(np.diff(y,axis=2))>=0.
        assert (y[:,0,:]<=y[:,1,:]).all()
        z[i].reshape(-1,len(R))[inds[mask]]=np.rint(y[:,0,:]*65535.).astype('u2')
        stat.append(dict(case=case,length=l,poses=len(k),valid=len(tab['tier']),sites=valid.size,clear=valid.sum(),
                     eligible=len(u),pairs=len(u)*len(tab['tier']),prep_s=prep,CUDA_s=runtime))
        for j,r in enumerate(R):
            n=y[:,0,j];q=y[:,1,j]
            checks.append(dict(case=case,length=l,ROM=r,cube=valid.size,hull=valid.sum(),box=len(u),arm=np.sum(k<=j),allowed=np.sum(tab['tier']<=j),
                touched=np.sum(q>0),approached=np.sum(n>0),nominal=q.sum(dtype='d'),force=n.sum(dtype='d'),positive=np.sum(n>.2),
                peak=n.max(initial=0)))
        if i%5==0:print(case,i+1,'sites',len(u),'CUDA',round(runtime,3),'elapsed',round(perf_counter()-start,1),flush=True)
    log.active=case+'_write'
    dump(BF/(case+'_guards.csv'),checks)
    dump(BF/(case+'_speed.csv'),stat)
    audit(case,z)
    with f.with_suffix('.tmp').open('wb') as fh:np.savez_compressed(fh,score=z,rmax=cutoff,**dict(zip('LRHBX',GRIDS)))
    f.with_suffix('.tmp').replace(f)
    s=pd.DataFrame(stat)
    put(meta,dict(case=case,shape=CONFIG[case],sha256=sha(f),seconds=perf_counter()-start,
        cuda=float(s.CUDA_s.sum()),prepare=float(s.prep_s.sum()),poses=int(s.poses.sum()),grid=int(z.size),
        pairs_max=int(s.pairs.sum()),positive=int(np.sum(z>0)),monitor=log.stats(case+'_cuda')))
    print(case,'wrote MB',round(f.stat().st_size/1e6,1),'wall',round(perf_counter()-start,1),flush=True)
@lru_cache(maxsize=2)
def field(case):
    with np.load(path(case)) as d:
        a=d['score'];cut=d['rmax']
        assert a.shape==SIZES
        return a,cut
def sample(case,pts,guard=True):
    v=np.asarray(pts,float).reshape(-1,5)
    a,d=field(case)
    idx=np.stack([(v[:,k]-g[0])/(g[-1]-g[0])*(len(g)-1) for k,g in enumerate(GRIDS)])
    f=map_coordinates(a,idx[ORDER],order=1,prefilter=False,mode='constant',output='f8')/65535.
    if guard:
        # Lower support envelope. Every corner uses one of the admitted planes.
        # Interpolating the max of planes can overestimate permissible radii.
        h=v[:,2];x=v[:,4];b=v[:,3]
        for j in range(0,len(x),1024):
            ok=b[j:j+1024]<=limit(case,x[j:j+1024],h[j:j+1024])
            f[j:j+1024]*=ok
    return f
def run():
    BF.mkdir(exist_ok=True,parents=True)
    f=pd.read_csv(BF/'pilot.csv')
    assert f.max_abs.max()<.001
    with Meter(.25) as log:
        for c in CONFIG:
            create(c,log)
            if log.records:dump(BF/('gpu_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(BF/'hardware.json',dict(model=model(),stats=log.stats()))
if __name__=='__main__':run()