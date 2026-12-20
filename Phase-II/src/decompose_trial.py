"""Family of observationally equivalent capture functions at a single phenotype."""
from split import *
from area import Scheme,Trial,Quantitative,Patch,make_seed,models
from closure import moment_path
from functools import lru_cache
from dataclasses import dataclass
from time import perf_counter
@dataclass(frozen=True)
class Choice:
    kind:str='label'
    side:str='original'
    blend:float=1.
    grid:int=0
    def __post_init__(self):
        assert self.side in ['original','up','down'] and 0<=self.blend<=1.
def endpoint_rows(n,G):
    return np.r_[:n,n*(G-1):G*n].astype(int)
def components(w,style,choice,defences=8):
    food=designs()[style]
    if choice.grid:
        assert food.bins==2
        food=Food(choice.grid,1.)
    m=basis(w,food) if defences==8 else Population(w,Box(3,3,3,defences,-.3,.3,.06,.06),food)
    s=Factorization(m);b=s.bounds(choice.kind)
    t={'up':b.lower,'down':b.upper,'original':s.t}[choice.side]
    t=choice.blend*t+(1.-choice.blend)*s.t
    return t[endpoint_rows(m.n,m.G)] if choice.grid else t
def rebuild(m,s,t):
    # Only replace pointwise strike and the corresponding charge columns.
    w=m.w;g=m.m;Q=g.n*g.G
    a,b,c=response(w,g.x,g.h,g.z,g.v)
    K=c[:,None]*shifted(t,a[:,None]-s.a0)*shifted(s.s-t,b[:,None]-s.b0)
    if np.array_equal(t,s.t):np.testing.assert_allclose(K,g.strike,rtol=3.e-13)
    m.table[:,:Q]=K
    m.table[:,Q:2*Q]=K*np.repeat(g.use,g.n,axis=1)
    # Trilinear lookup includes the reference as an explicit node.
    for r in m.mesh:assert np.min(abs(r))<1.e-14
    assert np.max(abs(m.evaluate(np.zeros((1,3)))-s.reference))<1.e-8
    assert np.max(abs(m.evaluate(np.zeros((1,3)))[0,:2*Q+2]-s.reference[:2*Q+2]))<1.e-12
    return m
@lru_cache(maxsize=6)
def build(w,style,choice,shape=(33,17,17)):
    m=Individuals(w,designs()[style],shape)
    s=Factorization(m.m)
    t=components(w,style,choice)
    assert len(t)==s.n
    return Quantitative(rebuild(m,s,t)),s,t
def forcing(m,f,n):
    k=m.m.K(logit(f)-logit(m.w.heavy))
    return np.tile(k,(n,1))
def stationary(c,law,rule='point'):
    q,s,t=build(c.w,c.style,law,c.shape)
    k=forcing(q.m,c.f,c.duration)
    sigma,env,new=c.rule.scales()
    if rule=='point':sigma=sigma*0.
    init=np.r_[round(c.scale*.60),np.zeros(3),sigma**2,(.78*k[0,:,None]*q.m.m.src).ravel(),env**2]
    profile=np.tile(np.r_[c.scale,1.,1.,new**2],(len(k),1))
    y,r,D=moment_path(q.m,k,profile,[0,280,1120,2240,4480],init,initial_scale=c.scale)
    x=s.slope(*s.inputs(c.f)).value(s.s,t)
    return x,y[0]
def pilot():
    for style in ('ends','log'):
        for b in ['label','local']:
            for f in [.65,.70,.735,.78,.825]:
                c=Trial(duration=4480,style=style,f=f)
                v=[stationary(c,Choice(b,side)) for side in ['down','original','up']]
                print(style,b,f,'fitness',np.round([l for l,y in v],3),'mean',np.round([y[-1,1] for l,y in v],3),'N',np.round([y[-1,0] for l,y in v]))
if __name__=='__main__':pilot()
