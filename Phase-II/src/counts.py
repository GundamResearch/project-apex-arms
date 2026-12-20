"""Census stress test for the deterministic lattice. No genetic interpretation of scale."""
from io_apex import *
from native import *
from population import *
import ctypes as C
from functools import lru_cache
def compiled(name,components,vector):
    source='\n'.join((ROOT/'src'/n).read_text('utf8') for n in components)
    import hashlib
    digest=hashlib.sha256(source.encode()).hexdigest()[:12]
    path=WORK/f'{name}_{digest}.c'
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():path.write_bytes(source.encode())
    return C.CDLL(str(build(vector,path)))
@lru_cache(maxsize=4)
def c_backend(vector):
    if vector and not has_simd():raise ValueError
    lib=compiled('census',['engine.c','draws.h','counts.c'],vector)
    lib.discrete.argtypes=[C.c_void_p]*16+[C.c_uint64,C.c_double]
    lib.discrete.restype=C.c_int
    lib.test_random.argtypes=[C.c_uint64,C.c_void_p,C.c_void_p,C.c_int,C.c_int]
    lib.test_random.restype=None
    return lib
COUNT_KEYS=('density','x','xx','h','z','small','kg','bite','turn','edge','lost','stock')
def make_seed(*key):
    return int(np.random.SeedSequence(key).generate_state(1,dtype=np.uint64)[0])
def integer_start(m,scale,seed,baseline=None):
    x=baseline if baseline is not None else m.initial()
    k=int(np.rint(x.P.sum()*scale))
    y=np.random.Generator(np.random.PCG64(seed)).multinomial(k,x.P/x.P.sum())
    return State(y/scale,x.R.copy())
class Census(Native):
    def __init__(self,m,vector=None):
        if vector is None:vector=has_simd()
        super().__init__(m,vector)
        self.sampler=c_backend(vector)
        b=m.box
        mesh=b.mesh()
        edge=((m.x<=mesh[0][0])|(m.x>=mesh[0][-1])|(m.h<=mesh[1][0])|(m.h>=mesh[1][-1])|(m.z<=mesh[2][0])|(m.z>=mesh[2][-1])).astype(float)
        self.summary=arr(np.stack([m.x,m.x**2,m.h,m.z,(m.x<np.log(.5)).astype(float),m.v['kg'],m.v['bite_N'],m.v['turn_rel'],edge]))
    def sample(self,state,seq,times,scale,seed,mode='coupled'):
        if scale<=0:raise ValueError
        times=np.ascontiguousarray(times,dtype=np.int32)
        K=self.schedule(seq)
        if not np.all(np.isfinite(K)) or np.any(K<=0):raise ValueError('supply')
        x=arr(np.r_[state.P,state.R.ravel()])
        if x.shape!=(self.NQ,) or x.min()<0 or not np.isfinite(x).all():raise ValueError('state')
        if times.ndim!=1 or (len(times)>0 and (times[0]<0 or times[-1]>len(K) or np.any(np.diff(times)<=0))):raise ValueError('times')
        dims=np.array([*self.m.box.shape(),self.m.n,self.m.G,len(K),len(times),MODES[mode],*self.reps],np.int32)
        stats=np.empty((len(times),len(COUNT_KEYS)));last=np.empty_like(x)
        args=(dims,self.par,*self.kinetics,K,*self.resource,x,times,stats,last,self.summary)
        code=self.sampler.discrete(*(u.ctypes.data for u in args),int(seed),float(scale))
        if code<0:raise ArithmeticError('census failure '+str(code))
        return self.decode(last),stats,code-1
def validate_random(n=1000000):
    mu=np.array([.015,.15,1.,3.,9.95,10.,17.,75.,300.,1.e4,5.e5])
    out=np.zeros((len(mu),6))
    c_backend(has_simd()).test_random(7041341,out.ctypes.data,mu.ctypes.data,len(mu),n)
    z=(out[:,0]-mu)/np.sqrt(mu/n)
    v=(out[:,1]-mu)/np.sqrt((mu+2*mu**2)/n)
    assert max(abs(z).max(),abs(v).max())<6
    assert max(abs(out[:,2]))<5./np.sqrt(n)
    assert max(abs(out[:,3]-1))<7.5/np.sqrt(n)
    return [dict(mu=b,n=n,empirical=a[0],variance=a[1],zmean=r,zvar=s,normal_mean=a[2],normal_var=a[3],uniform_mean=a[4],zero_share=a[5]) for a,b,r,s in zip(out,mu,z,v)]
def smoke():
    import time
    print('random',validate_random(150000)[-1])
    for style in [Food(),Food(11,1.)]:
        m=Population(BASELINE,COARSE,style)
        c=Census(m)
        for scale in [25,250,2500,25000]:
            st=integer_start(m,scale,4610)
            t=time.perf_counter()
            z,y,lost=c.sample(st,paths(post=360)[0],[100,240,400,600],scale,481)
            print(style.bins,scale,lost,np.round(y[:,1],3),np.round(y[:,0]*scale),round(time.perf_counter()-t,4))
if __name__=='__main__':smoke()
