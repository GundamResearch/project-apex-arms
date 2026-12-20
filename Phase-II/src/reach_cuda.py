"""CUDA implementation and case driver. Run full after the smoke comparison."""
from reach import *
from device_log import cp,model,Meter,sync
import sys,time
SRC=ROOT/'src'/'reach_field.cu'
@lru_cache
def kernel(wide):
    fun=cp.RawKernel(SRC.read_text(encoding='utf8'),'study',options=('-std=c++17','--fmad=false')+(('-DWIDE=1',) if wide else ()))
    fun.compile()
    return fun
def calc(name,R,L,res,grid=DEF_GRID,wide=False,return_pose=False,only_pose=False,theta=None):
    f=kernel(wide)
    if theta is None:theta=angles(R,res,name)
    p=geom(name)
    h=hull(name)
    _,_,z,b,x=grid
    s=np.r_[x[0],b[0],z[0],x[1]-x[0],b[1]-b[0],z[1]-z[0],WINDOW]
    L=np.atleast_1d(L)
    nt,nl=len(theta),len(L)
    out=cp.zeros(1 if only_pose else (nl,len(z),len(b),len(x)),np.float32)
    dtype=np.float64 if wide else np.float32
    poses=cp.empty((nl,nt,4) if return_pose else 1,dtype=dtype)
    args=[cp.asarray(np.ascontiguousarray(q,dtype)) for q in [p,theta,L,h,s]]
    args.extend(map(np.int32,[len(h),nt,nl,0 if only_pose else len(x),len(b),len(z),return_pose]))
    f(((nt+127)//128,nl),(128,),(*args,out,poses))
    return out.get(),poses.get() if return_pose else None
def smoke():
    for wide in [False,True]:
        res=(9,11,7)
        points=np.column_stack([g for g in np.meshgrid([.08,.16],[.56,.72],[.24,.56],indexing='ij')]).reshape(-1,3)
        v,q=calc('basis',1,1,res,wide=wide,return_pose=True)
        ref=pose(angles(1,res))
        print(model(),wide,'poses',np.max(abs(ref-q[0])),np.mean(ref[:,3]>0),'max',v.max(),flush=True)
        assert np.max(abs(ref-q[0]))<(2e-12 if wide else 1e-5)
        k=np.argwhere(v[0]>.03)[::17]
        G=np.stack([g[k[:,i]] for i,g in enumerate(DEF_GRID[2:])],1)[:,::-1]
        err=max(abs(direct(ref,G)-v[0][tuple(k.T)]))
        print('score_max_delta',err,flush=True);assert err<2e-5
def batch(res=(49,53,25),names=TYPE):
    FIELDS.mkdir(exist_ok=True,parents=True)
    d=DEF_GRID
    meta=[]
    with Meter(.2) as log:
        info=model()
        for name in names:
            v=np.empty([len(w) for w in d],'f')
            log.active=name
            start=time.perf_counter()
            for j,r in enumerate(d[1]):
                v[:,j],_=calc(name,r,d[0],res)
            t=time.perf_counter()
            log.active='write'
            save(name,v)
            stats=dict(name=name,n=int(len(d[0])*len(d[1])*np.prod(res)),targets=v.size,res=res,
               wall_calc_s=t-start,wall_file_s=time.perf_counter()-t,sha256=sha(field_file(name)),occupied=float((v>0).mean()),
               mean=float(v.mean()),peak=float(v.max()),monitor=log.stats(name))
            print(name,stats['n'],round(t-start,2),round(stats['occupied'],5),flush=True)
            put(FIELDS/(name+'.json'),stats)
            meta.append(stats)
    if log.records:dump(FIELDS/'gpu.csv',log.records)
    put(FIELDS/'device.json',dict(device=info,meter=log.stats(),cases=meta))
if __name__=='__main__':
    smoke()
    if '--full' in sys.argv:batch()