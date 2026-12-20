"""Recompute rare deterministic trajectories with normalized frequencies."""
from texture import *
from counts import compiled
from native import Native,has_simd,arr
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
D=OUT/'rare_audit'
@lru_cache(maxsize=2)
def alternative(vector):
    dll=compiled('normal',['engine.c','renormalize.c'],vector)
    dll.normalized.argtypes=[C.c_void_p]*15;dll.normalized.restype=C.c_int
    return dll
def log_run(m,supply,times,initial=None,vector=None):
    if vector is None:vector=has_simd()
    op=Native(m,vector)
    start=m.initial() if initial is None else initial
    y=arr(np.r_[start.P,start.R.ravel()])
    times=np.ascontiguousarray(times,dtype=np.int32);K=op.schedule(supply)
    assert np.all(np.diff(times)>0) and 0<=times[0]<=times[-1]<=len(K)
    dims=np.array([*m.box.shape(),m.n,m.G,len(K),len(times),0,*op.reps],np.int32)
    states=np.empty((len(times),len(y)));logs=np.empty(len(times))
    args=(dims,op.par,*op.kinetics,K,*op.resource,y,times,states,logs)
    problem=alternative(vector).normalized(*(a.ctypes.data for a in args))
    if problem:raise ArithmeticError(problem)
    np.testing.assert_allclose(states[:,:m.N].sum(1),1.,rtol=3.e-13)
    assert np.isfinite(states).all() and np.isfinite(logs).all() and states.min()>=0.
    return states,logs
def rare_cases():
    for k in SPECTRA:
        for j in range(8):
            z=load(k,j)
            for i,d,r,u in np.argwhere(z[...,4].min(-1)<1.e-8):
                yield k,j,int(i),int(d),int(r),int(u),z[i,d,r,u]
def rerun(args):
    k,b,i,d,r,u,a=args
    w=design(b)[i];m=Population(w,COARSE,SPECTRA[k])
    length=STEPS[d];f=FS[r];p=profiles(f,k);name=list(p)[u]
    base=p['fixed'][0][None,:]
    times=np.r_[PRE+np.arange(TILES+1)*length,PRE+length*TILES+np.array(AFTER[1:])]
    seq=w.stock*np.r_[np.repeat(base,PRE,0),np.repeat(p[name],length,0),np.repeat(base,AFTER[-1],0)]
    states,logs=log_run(m,seq,times)
    a1=projected(states);a1[:,4]=np.exp(logs)
    use=np.isfinite(a)
    err=np.max((np.abs(a-a1)/(1.+np.abs(a1)))[use])
    std=(a[:,4]>1.e-140)&np.isfinite(a[:,0])
    good_error=np.max(abs(a[std,0]-a1[std,0]))
    assert good_error<2.e-7
    v=dict(spectrum=k,block=b,world=i,steps=length,f=f,path=name,nupdates=len(seq),previous_min=a[:,4].min(),
         min_log10=logs.min()/np.log(10.),mean_missing=int(np.sum(~np.isfinite(a[:,0]))),
         x_old=a[TILES,0],x_rescaled=a1[TILES,0],absolute_error=good_error,relative_all=err)
    table=pd.DataFrame(a1,columns=METRICS).assign(log_density=logs,step=times,spectrum=k,block=b,world=i,steps=length,f=f,path=name)
    return v,table
def run():
    D.mkdir(exist_ok=True,parents=True)
    alt=alternative(has_simd())
    cases=list(rare_cases());t=time.perf_counter()
    print('Rare trajectories',len(cases),flush=True)
    with ThreadPoolExecutor(int(os.environ.get('APEX_JOBS',3))) as pool:out=list(pool.map(rerun,cases))
    a=pd.DataFrame([u for u,v in out]);a.to_csv(D/'checks.csv',index=False)
    pd.concat([v for u,v in out],ignore_index=True).to_csv(D/'profiles.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    d=dict(n=len(cases),seconds=time.perf_counter()-t,updates=int(a.nupdates.sum()),log10_min=float(a.min_log10.min()),
          max_error=float(a.absolute_error.max()),maximum_scaled=float(a.relative_all.max()),missing=int(a.x_old.isna().sum()))
    print(d)
    put(D/'statistics.json',d)
if __name__=='__main__':run()
