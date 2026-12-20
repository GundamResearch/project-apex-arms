"""Optional reentrant C17 backend. Build products stay in a private work directory."""
import ctypes as C,platform,sys,subprocess,shutil
import numpy as np
from io_apex import ROOT,Path,OUT,os,sha
from population import Population,MODES,State
from functools import lru_cache
SRC=ROOT/'src/engine.c'
WORK=Path(os.environ.get('APEX_WORK',str(OUT/'build')))/'bin'
def has_simd():
    from numpy._core._multiarray_umath import __cpu_features__ as hw
    return all(hw.get(v,False) for v in ('AVX512F','AVX512DQ','AVX512BW','AVX512VL'))
def build(vector=True,src=SRC):
    src=Path(src);WORK.mkdir(parents=True,exist_ok=True)
    suffix='.dll' if os.name=='nt' else '.so'
    flags=['-march=x86-64-v4','-DAPEX_AVX512=1'] if vector else ['-fno-vectorize','-fno-slp-vectorize']
    prefix=[sys.executable,'-m','ziglang','cc']
    if os.name!='nt' and shutil.which('clang'):prefix=['clang']
    if vector and 'ziglang' in prefix:flags[0]='-march=x86_64_v4'
    dest=WORK/(src.stem+('_avx_' if vector else '_scalar_')+sha(src)[:12]+suffix)
    if dest.exists():return dest
    cmd=prefix+['-std=c17','-O3','-fPIC','-ffp-contract=off','-fno-math-errno','-shared',*flags,str(src),'-o',str(dest)]
    if os.name!='nt':cmd+=['-lm']
    subprocess.run(cmd,check=True)
    return dest
@lru_cache(maxsize=2)
def backend(vector=True):
    if vector and not has_simd():raise ValueError('AVX-512 unavailable')
    lib=C.CDLL(str(build(vector)))
    lib.backend.restype=C.c_int
    if lib.backend()!=(512 if vector else 0):raise ValueError('wrong kernel')
    lib.epoch.argtypes=[C.c_void_p]*15
    lib.epoch.restype=C.c_int
    return lib
def arr(v):return np.ascontiguousarray(v,dtype=np.float64)
class Native:
    def __init__(self,model:Population,vector=True):
        self.m=model
        self.dll=backend(vector)
        w=model.w;box=model.box
        self.N=int(model.N)
        self.Q=int(model.G*model.n)
        self.NQ=self.N+self.Q
        self.par=[w.survival,w.selection,w.interference,w.immigration]
        self.reps=[]
        assert self.N*self.Q<2**31
        for h,s in zip(box.widths(),[w.sx,w.sh,w.sz]):
            q=(s/h)**2
            k=max(1,int(np.ceil(q/.82)))
            self.reps.append(k if q else 0)
            self.par.append(.5*q/k)
        self.par=arr(self.par)
        self.kinetics=list(map(arr,[model.strike.T,model.rawuse.T,model.cost,model.cap]))
        self.resource=list(map(arr,[model.growth,model.src,model.k,model.T[3].T]))
        assert [a.size for a in self.kinetics]==[self.N*self.Q]*2+[self.N]*2
        assert [a.size for a in self.resource]==[self.Q,model.n,model.G,model.n**2]
    def schedule(self,seq):
        u=np.asarray(seq)
        if u.ndim==2 and u.shape[1]==self.m.G:return arr(u)
        if u.ndim!=1:raise ValueError('use 1D shifts or a time × guild supply table')
        v,j=np.unique(u,return_inverse=True)
        if len(v)==0:return np.zeros((0,self.m.G))
        return np.stack([self.m.K(a) for a in v])[j]
    def decode(self,w):
        return State(w[:self.N],w[self.N:].reshape(self.m.G,self.m.n))
    def trace(self,seq,state=None,times=(),mode='coupled'):
        K=self.schedule(seq)
        if not np.all(np.isfinite(K)) or np.any(K<=0):raise ValueError('supply')
        s=state if state is not None else self.m.initial()
        if s.P.shape!=(self.N,) or s.R.shape!=(self.m.G,self.m.n):raise ValueError('state shape')
        a=arr(np.r_[s.P,s.R.ravel()])
        if a.min()<0 or not np.isfinite(a).all():raise ValueError('starting state')
        times=np.ascontiguousarray(times,dtype=np.int32)
        if times.ndim!=1 or (len(times)>0 and (times[0]<0 or times[-1]>len(K) or np.any(np.diff(times)<=0))):raise ValueError('times')
        dims=np.array([*self.m.box.shape(),self.m.n,self.m.G,len(K),len(times),MODES[mode],*self.reps],np.int32)
        output=np.empty((len(times),self.NQ))
        last=np.empty(self.NQ)
        args=(dims,self.par,*self.kinetics,K,*self.resource,a,times,output,last)
        code=self.dll.epoch(*(x.ctypes.data for x in args))
        if code:raise ArithmeticError('epoch code %d'%code)
        if not np.isfinite(last).all() or last.min()<0:raise ArithmeticError('bad terminal density')
        return self.decode(last),{int(t):self.decode(b) for t,b in zip(times,output)}
    def run(self,seq,state=None,mode='coupled'):
        return self.trace(seq,state,mode=mode)[0]
if __name__=='__main__':
    from population import *
    import time
    for vector in [True,False]:
        if vector and not has_simd():continue
        print(build(vector),flush=True)
        p=Population()
        alg=Native(p,vector)
        seq=paths()[0]
        t=time.perf_counter()
        s=alg.run(seq)
        print('elapsed',time.perf_counter()-t, 'x',p.stats(s)['x'],flush=True)
