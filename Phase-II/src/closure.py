"""Moment closure for unsampled ecological histories. A new, approximate forecast
of the individual-based model under an explicitly neutral variance recurrence.
It can be wrong even when deterministic arithmetic is exact.
"""
from area import *
from individual import expected
R=OUT/'closure'
MOMENTS=['N','x','h','z','gx','gh','gz','bx','bh','bz','density','w','reflections','coordinates']
RULES_M={'dynamic':0,'fixed':1,'instant':2}
NOISE={'none':0,'counts':1,'drift':2}
@lru_cache(maxsize=2)
def core(vector):
    dll=compiled('moments',['draws.h','individuals.c','closure.c'],vector)
    dll.moments.argtypes=[C.c_void_p]*13;dll.moments.restype=C.c_int
    return dll
def moment_path(m,schedule,profile,times,start,*,initial_scale,model='dynamic',noise='none',seeds=(0,),pooled=False):
    K=arr(schedule);p=arr(profile);x=arr(start)
    t=np.ascontiguousarray(times,dtype=np.int32)
    z=np.ascontiguousarray(seeds,dtype=np.uint64)
    assert K.shape==(len(schedule),m.m.G) and np.isfinite(K).all() and (K>0.).all()
    assert p.shape==(len(K),6) and np.isfinite(p).all() and (p[:,0]>0.).all() and (p[:,1:]>=0).all()
    assert x.shape==(10+m.m.G*m.m.n,) and np.isfinite(x).all() and x[0]>=0. and x[4:].min()>=0
    assert np.all(np.diff(t)>0.) and t[0]>=0 and t[-1]<=len(K) and initial_scale>0.
    assert z.ndim==1 and len(z)>0
    n=len(z)
    dll=core(m.vector)
    d,a=m.inputs(len(K),len(t),0,64,0,initial_scale,Inheritance())
    conf=np.array([RULES_M[model],NOISE[noise],n,int(pooled)],np.int32)
    y=np.empty((n,len(t),len(MOMENTS)))
    end=np.empty((n,m.m.G,m.m.n));diag=np.empty((n,3))
    args=(d,a,m.table,m.params,x,p,K,t,conf,y,end,diag,z)
    status=dll.moments(*(v.ctypes.data for v in args))
    if status:raise RuntimeError(('moment map',status))
    if not np.isfinite(y[:,:,0]).all() or not np.isfinite(end).all() or end.min()<0:raise ArithmeticError
    return y,end,diag
def prepare(c,mode='chosen',a=1,b=1):
    q,pre,low,hi,*_=recipe(c)
    sigma,env,nu=c.rule.scales()
    init=np.r_[round(c.scale*.6),np.zeros(3),sigma**2,(.78*q.m.m.basal[:,None]*q.m.m.src).ravel(),env**2]
    K=np.concatenate([pre,low,hi])
    profile=np.tile(np.r_[c.scale,1.,1.,nu**2],(len(K),1))
    i=c.pre;j=i+c.duration
    profile[i:j,0]*=a;profile[j:,0]*=b
    if mode=='random':profile[i:j,1]=0.
    if mode=='matched':profile[i:j,3:]/=a
    if mode=='neutral':profile[:,1]=0.
    if c.rule.uniform:profile[:,1]=0.
    return q.m,K,profile,init
def identity(c=Trial(duration=4480)):
    from population import safe_ratio
    m,K,profile,x=prepare(c)
    y,end,d=moment_path(m,K[:1],profile[:1],[0,1],x,initial_scale=c.scale)
    start=y[0,0];out=y[0,1]
    l=np.sqrt(3.*(x[4:7]+x[-3:]))
    shape=np.repeat(np.eye(3)*l,2,axis=0)*np.tile([-1.,1.],3)[:,None]
    weights,resources=expected(m.w,(shape,x[7:-3].reshape(m.m.G,m.m.n)),m.evaluate(shape,'scipy'),(6*c.scale/x[0],m.m),K[0])
    np.testing.assert_allclose(out[0],x[0]*weights.mean(),rtol=1.e-12)
    np.testing.assert_allclose(end[0],resources,rtol=1.e-12)
    cov=shape.T@weights/weights.sum()
    np.testing.assert_allclose(out[1:4],x[4:7]/(x[4:7]+x[-3:])*cov,atol=1.e-13)
    print('moment identity ok',c.style)
def example():
    for style in ['ends','log']:
        c=Trial(duration=4480,style=style)
        identity(c)
        m,k,p,x=prepare(c)
        for rule in RULES_M:
            y,end,d=moment_path(m,k,p,[0,100,1220,2340,4580,4640,4740,9060,9220],x,initial_scale=c.scale,model=rule)
            print(style,rule,'x',y[0,:,1].round(3),'N',y[0,:,0].round(1),'GV',np.sqrt(y[0,4,4]).round(4))
        for noise in ['counts','drift']:
            y,r,s=moment_path(m,k,p,[4580,4640,9220],x,initial_scale=c.scale,noise=noise,seeds=np.arange(22050,22082))
            print(noise,np.nanmean(y[:,:,1],0).round(3),(y[:,:,0]>0).sum(0))
if __name__=='__main__':example()
