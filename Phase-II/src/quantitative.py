"""Finite additive components for idealized body-size traits.
An alternative to the fixed-scatter and copy rules in individual.py.
All arrays are synthetic numerical contributions to log traits.
"""
from individual import *
from variation import reference
from turnover import schedule
from dataclasses import field
@dataclass(frozen=True)
class Scheme:
    components:int=16
    mode:str='separate'
    new_ratio:float=.001
    strength:float=1.
    residual:float=1.
    initial:float=1.
    uniform:bool=False
    def __post_init__(self):
        assert 0<self.components<=64 and self.mode in MATING
        assert min(self.new_ratio,self.strength,self.residual,self.initial)>=0.
    def scales(self):
        a,e=reference()
        return self.initial*self.strength*a,self.residual*self.strength*e,self.strength*e*np.sqrt(self.new_ratio)
MATING=('pooled','separate','female','harmonic')
REPORT=COLUMNS+['a_x','a_h','a_z','sa_x','sa_h','sa_z','female','edge_x']
class Patch(NamedTuple):
    bodies:np.ndarray
    R:np.ndarray
    additive:np.ndarray
    sex:np.ndarray
    @property
    def n(self):return len(self.sex)
@dataclass
class Trip:
    end:Patch
    obs:np.ndarray
    extinct:int
    minimum:int
    reproductive_loss:int
    work:int
    weights:np.ndarray
    parents:np.ndarray
    cycles:int
@lru_cache(maxsize=2)
def addon(vector):
    if vector and not has_simd():raise ValueError('AVX-512 unavailable')
    t=compiled('additive',['draws.h','individuals.c','quantitative.c'],vector)
    t.quantitative.argtypes=[C.c_void_p]*18+[C.c_uint64];t.quantitative.restype=C.c_int
    return t
class Quantitative:
    def __init__(self,m):
        self.m=m
        self.dll=addon(m.vector)
    def initial(self,k,seed,rule,n=None,mean=(0.,0.,0.)):
        if n is None:n=int(round(.60*k))
        L=rule.components;sd,env,_=rule.scales()
        g=np.random.default_rng(seed)
        coeff=sd[:,None,None]/np.sqrt(2.*L)*g.standard_normal((n,3,L,2))
        coeff+=np.array(mean)[:,None,None]/(2.*L)
        body=coeff.sum(axis=(-1,-2))+env*g.standard_normal((n,3))
        bounds=self.m.bounds
        lo,hi=bounds.T;w=hi-lo
        body=hi-np.abs((body-lo)%(2.*w)-w)
        self.m.check(body)
        return Patch(body,.78*self.m.m.basal[:,None]*self.m.m.src,coeff,g.integers(0,2,n,dtype=np.int32))
    def travel(self,s,u,t,k,seed,rule):
        sim=self.m
        sim.check(s.bodies)
        n=s.n;L=rule.components
        if s.additive.shape!=(n,3,L,2) or s.bodies.shape!=(n,3) or s.sex.shape!=(n,):raise ValueError('population shape')
        if not np.isin(s.sex,[0,1]).all() or not np.isfinite(s.additive).all():raise ValueError('latent')
        if s.R.shape!=(sim.m.G,sim.m.n) or np.any(s.R<0) or not np.isfinite(s.R).all():raise ValueError('stock')
        if k<=0:raise ValueError('scale')
        supply=arr(u)
        if supply.ndim==1:supply=np.stack([sim.m.K(i) for i in u])
        if supply.shape!=(len(u),sim.m.G) or np.any(supply<=0.) or not np.isfinite(supply).all():raise ValueError('schedule')
        t=np.ascontiguousarray(t,dtype=np.int32)
        if t.ndim!=1 or (len(t)>0 and (min(t)<0 or max(t)>len(supply) or np.any(np.diff(t)<=0))):raise ValueError('snapshots')
        _,env,new=rule.scales()
        z=arr(np.r_[new,env]);cap=int(max(n+128,5*k+128))
        for a in range(6):
            if cap*6*L>1<<28:raise MemoryError('cohort state exceeds working allocation')
            dims,par=sim.inputs(len(supply),len(t),n,cap,0,k,Inheritance())
            dims=np.r_[dims,[L,MATING.index(rule.mode),int(rule.uniform)]].astype(np.int32)
            y=np.empty((len(t),len(REPORT)))
            end=np.empty((cap,3));endR=np.empty_like(s.R,dtype=float)
            G=np.empty((cap,3,L,2));roles=np.empty((cap,3),np.int32)
            meta=np.zeros(5,np.int32);diag=np.zeros(cap+1)
            args=(dims,par,sim.table,sim.params,arr(s.bodies),arr(s.R),arr(s.additive),np.ascontiguousarray(s.sex,dtype=np.int32),z,supply,t,y,end,endR,G,roles,meta,diag)
            status=self.dll.quantitative(*(x.ctypes.data for x in args),int(seed))
            if status==-12:cap*=2;continue
            break
        if status:raise RuntimeError(('quantitative',status))
        p,lost,tmp,tcount,empty=map(int,meta)
        assert tcount==len(t) and (empty==lost if rule.mode=='pooled' else (empty>=0 or lost<0))
        final=Patch(end[:p].copy(),endR,G[:p].copy(),roles[:p,2].copy())
        sim.check(final.bodies)
        if np.any(endR<0) or not np.isfinite(endR).all():raise ArithmeticError
        return Trip(final,y,lost,tmp,empty,int(diag[-1]),diag[:n],roles[:p,:2].copy(),len(u) if lost<0 else lost)
def check():
    q=Quantitative(Individuals(shape=(17,9,9)))
    for mode in MATING:
        m=Scheme(mode=mode)
        p=q.initial(100,139,m)
        x,y,z=schedule(q.m,f=.735,h=160)
        s=q.travel(p,x,[100],100,712,m)
        t=q.travel(s.end,y,[70,140,300],100,713,m)
        print(mode,s.end.n,t.end.n,t.work,t.obs[:,1],t.obs[:,17])
if __name__=='__main__':check()