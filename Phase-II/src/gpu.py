"""Optional CUDA ensembles. Every trajectory also has a CPU reference implementation."""
import numpy as np,os,site
from pathlib import Path
from functools import lru_cache
from population import *
import time
if os.name=='nt' and os.environ.get('CUDA_PATH'):
    home=Path(os.environ['CUDA_PATH'])
    if home.parent.name=='nvidia' and str(home.parents[3]) not in site.PREFIXES:site.PREFIXES.insert(0,str(home.parents[3]))
    os.environ.setdefault('CUPY_CACHE_IN_MEMORY','1')
import cupy as cp
SRC=Path(__file__).with_name('replay.cu')
@lru_cache(maxsize=24)
def kernel(shape,g,d,wide):
    x,h,z=shape
    opts=(f'-DNX={x}',f'-DNH={h}',f'-DNZ={z}',f'-DNG={g}',f'-DND={d}','-std=c++17')
    if wide:opts+=('-DREAL=double','-DWIDE=1')
    fun=cp.RawKernel(SRC.read_text('utf-8'),'replay',options=opts)
    size=(2*x*h*z+3*g*d+9+g)*(8 if wide else 4)
    available=cp.cuda.Device().attributes['MaxSharedMemoryPerBlockOptin']
    if size>available:raise ValueError(f'CUDA shared memory {size}>{available}. Use CPU for this resolution.')
    fun.compile()
    if size>48000:fun.max_dynamic_shared_size_bytes=size
    return fun,size
def coefficients(m):
    w=m.w;theta=[w.survival,w.selection,w.interference,w.immigration];counts=[]
    for h,s in zip(m.box.widths(),[w.sx,w.sh,w.sz]):
        q=(s/h)**2
        c=max(1,int(np.ceil(q/.82)))
        theta.append(q/(2*c));counts.append(c if s else 0)
    return np.concatenate((np.r_[theta,counts,0,0],m.cost,m.cap,m.k,m.src,m.T[3].T.ravel(),m.growth.ravel()))
def pack(states):
    return np.stack([np.r_[s.P,s.R.ravel()] for s in states])
def unpack(m,v):
    return State(v[:m.N],v[m.N:].reshape(m.G,m.n))
class Batch:
    def __init__(self,models,wide=False):
        first=models[0]
        assert all(m.box==first.box and m.G==first.G for m in models)
        self.fun,self.bytes=kernel(first.box.shape(),first.G,first.n,wide)
        self.dtype=np.float64 if wide else np.float32
        self.N=int(first.N);self.G=first.G;self.Q=self.G*first.n
        self.ct=len(models);self.width=self.N+self.Q
        # One immutable table may drive many independent histories.
        self.S=cp.asarray(np.stack([m.strike.T for m in models]).astype(self.dtype,order='C'))
        self.E=cp.asarray(np.stack([m.rawuse.T for m in models]).astype(self.dtype,order='C'))
        self.A=cp.asarray(np.stack([coefficients(m) for m in models]).astype(self.dtype,order='C'))
        assert self.A.shape==(self.ct,12+2*self.N+self.G+first.n+first.n**2+self.Q)
        self.wide=wide
    def init(self,initial,inputs,owner=None):
        b=initial.shape[0]
        assert initial.shape==(b,self.width)
        assert inputs.ndim==3 and inputs.shape[0]==b and inputs.shape[2]==self.G
        assert np.isfinite(inputs).all() and inputs.min()>0
        if owner is None:owner=np.zeros(b,np.int32) if self.ct==1 else np.arange(b,dtype=np.int32)
        assert len(owner)==b and np.min(owner)>=0 and np.max(owner)<self.ct
        self.ids=cp.asarray(np.ascontiguousarray(owner,np.int32))
        self.sequence=cp.asarray(np.ascontiguousarray(inputs,self.dtype))
        self.current=cp.asarray(np.ascontiguousarray(initial,self.dtype))
        self.next=cp.empty_like(self.current)
        self.b=b
    def step(self,i,k):
        if i+k>self.sequence.shape[1]:raise ValueError
        self.fun((self.b,),(256,),(self.S,self.E,self.A,self.sequence,self.ids,self.current,self.next,np.int32(k),np.int32(i),np.int32(self.sequence.shape[1])),shared_mem=self.bytes)
        self.current,self.next=self.next,self.current
    def execute(self,chunk=12,begin=0,end=None):
        end=self.sequence.shape[1] if end is None else end
        for i in range(begin,end,chunk):self.step(i,min(chunk,end-i))
    def output(self):
        v=self.current.get().astype(float)
        if not np.all(np.isfinite(v)) or np.min(v)<0:raise ArithmeticError('nonfinite CUDA state')
        return v
    def run(self,initial,inputs,owner=None,chunk=12):
        self.init(initial,inputs,owner)
        self.execute(chunk)
        return self.output()
def smoke():
    from native import Native
    from scipy.stats import qmc
    print(cp.cuda.runtime.getDeviceProperties(0)['name'])
    for bx,food,prec in [(COARSE,Food(),True),(STANDARD,Food(),False),(COARSE,Food(11,.5),False)]:
        m=Population(BASELINE,bx,food)
        gpu=Batch([m],prec)
        n=256
        seq=np.repeat(np.array([m.K(-1.),m.K(1.),m.K()]),[20,20,40],axis=0)
        s=np.stack([seq]*n)
        init=pack([m.initial()]*n)
        gpu.init(init,s)
        cp.cuda.Stream.null.synchronize()
        t=time.perf_counter()
        gpu.execute(8)
        cp.cuda.Stream.null.synchronize()
        a=gpu.output()
        dur=time.perf_counter()-t
        ref=Native(m).run(seq)
        print(bx.shape(),food.bins,prec,'bytes',gpu.bytes,'regs',gpu.fun.num_regs,'seconds',round(dur,5),'individual steps/ms',round(n*len(seq)*m.N/dur*1e-3),'max',np.max(abs(a-pack([ref]))),'L1',abs(a[0]-pack([ref])).sum(),flush=True)
if __name__=='__main__':smoke()