"""Overlapping post-entry cohorts based on alternative fossil growth curves.
No year-to-simulation conversion. Terminal age and reproduction are hypotheses.
"""
from quantitative import *
from growth import size_fraction,clock,ORDER
from design import designs
from functools import cached_property
from scipy.special import expit,logit
AGE_REPORT=REPORT+['mature','mature_female','kg_ratio_current','x_current','kg_ratio_mature_target','x_mature_target','exposed','age_tick']
@dataclass(frozen=True)
class Life:
    growth:str='A'
    entry:float=.20
    maturity:float=.60
    tick:float=5.
    extension:float=10.
    retention:float=.75
    juvenile_relief:float=.75
    juvenile_energy:float=1.
    elasticity:float=1.
    allometry_h:float=0.
    allometry_z:float=0.
    growth_cost:float=0.
    def __post_init__(self):
        assert self.growth in ORDER and 0.<self.entry<.95 and 0.<self.maturity<1.
        assert 0.<self.retention<1. and 0.<=self.juvenile_relief<=1.
        assert min(self.tick,self.elasticity)>0. and self.extension>=0. and self.growth_cost>=0.
    @cached_property
    def nodes(self):
        t0=clock(self.entry,self.growth)
        t1=clock(.95,self.growth)
        return np.arange(t0,t1+self.extension,self.tick)
    @cached_property
    def fractions(self):return size_fraction(self.nodes,self.growth)
    @cached_property
    def l(self):return self.retention**np.arange(len(self.nodes))
    @cached_property
    def mat(self):return (self.fractions>=self.maturity).astype(float)
    @cached_property
    def fec(self):
        assert self.mat.sum()>0
        return self.mat/(self.mat@self.l)
    @cached_property
    def gen(self):
        return float((np.arange(len(self.nodes))+1)@(self.l*self.fec))
    def projection(self):
        m=np.diag(np.repeat(self.retention,len(self.nodes)-1),-1)
        m[0]=self.fec
        return m
    @cached_property
    def history(self):
        a=self.fractions
        share=1.-self.juvenile_relief*np.clip((.60-a)/.4,0.,1.)
        return arr(np.column_stack([a,share,np.full(len(a),np.log1p(-self.retention)),self.fec,
                   np.full(len(a),self.elasticity),np.full(len(a),self.juvenile_energy)]))
def life_table(sim,life):
    x,h,z=sim.m.x,sim.m.h,sim.m.z
    v=np.empty((len(life.nodes),len(x),sim.width))
    for k,t in enumerate(life.fractions):
        log=np.log(t)
        current=np.column_stack([x+log,h+life.allometry_h*log,z+life.allometry_z*log])
        v[k]=reference_values(sim.w,sim.food,current,sim.m.d)
        if life.growth_cost:
            change=size_fraction(life.nodes[k]+life.tick,life.growth)-t
            v[k,:,2*sim.m.G*sim.m.n]+=life.growth_cost*np.exp(x)*max(change,0.)
    if not np.all(np.isfinite(v)) or np.min(v[:,:,:2*sim.m.G*sim.m.n+2])<=0:raise ArithmeticError('age table')
    return arr(v)
class Cohort(NamedTuple):
    p:Patch
    age:np.ndarray
    @property
    def n(self):return self.p.n
@dataclass
class Follow:
    end:Cohort
    obs:np.ndarray
    lost:int
    reproductive_loss:int
    minimum:int
    work:int
    born:int
    retained:int
    cycles:int
    parents:np.ndarray
    audit:np.ndarray
@lru_cache(maxsize=2)
def age_lib(vector):
    if vector and not has_simd():raise ValueError
    a=compiled('ages',['draws.h','individuals.c','quantitative.c','cohorts.c'],vector)
    a.ages.argtypes=[C.c_void_p]*21+[C.c_uint64];a.ages.restype=C.c_int
    return a
class Overlap:
    def __init__(self,m,life=Life()):
        self.m=m;self.life=life;self.q=Quantitative(m);self.dll=age_lib(m.vector)
        self.table=life_table(m,life)
        self.stages=len(life.nodes)
        self.fields=AGE_REPORT+[f'class_{i}' for i in range(self.stages)]
    def initial(self,k,seed,rule):
        a=self.q.initial(k,make_seed(seed,0),rule)
        p=self.life.l
        age=np.random.default_rng(make_seed(seed,1)).choice(len(p),size=a.n,p=p/p.sum())
        return Cohort(a,np.ascontiguousarray(age,dtype=np.int32))
    def travel(self,patch,u,t,k,seed,rule):
        s,age=patch
        sim=self.m
        sim.check(s.bodies)
        n=s.n;L=rule.components
        if s.additive.shape!=(n,3,L,2) or s.bodies.shape!=(n,3) or s.sex.shape!=(n,) or age.shape!=(n,):raise ValueError('population shape')
        if (age<0).any() or (age>=self.stages).any() or self.stages>80:raise ValueError('stage')
        if not np.isin(s.sex,[0,1]).all() or not np.isfinite(s.additive).all():raise ValueError('latent')
        if s.R.shape!=(sim.m.G,sim.m.n) or np.any(s.R<0) or not np.isfinite(s.R).all():raise ValueError('stock')
        if k<=0:raise ValueError('scale')
        supply=arr(u)
        if supply.ndim==1:supply=np.stack([sim.m.K(i) for i in u])
        if supply.shape!=(len(u),sim.m.G) or np.any(supply<=0) or not np.isfinite(supply).all():raise ValueError('schedule')
        t=np.ascontiguousarray(t,dtype=np.int32)
        if t.ndim!=1 or (len(t)>0 and (min(t)<0 or max(t)>len(supply) or np.any(np.diff(t)<=0))):raise ValueError('times')
        _,env,new=rule.scales()
        z=arr(np.r_[new,env]);cap=int(max(n+128,6*k+128))
        for a in range(6):
            if cap*6*L>1<<28:raise MemoryError('state')
            dims,par=sim.inputs(len(supply),len(t),n,cap,0,k,Inheritance())
            dims=np.r_[dims,[L,MATING.index(rule.mode),int(rule.uniform),self.stages]].astype(np.int32)
            y=np.empty((len(t),len(self.fields)))
            end=np.empty((cap,3));endR=np.empty_like(s.R,dtype=float)
            G=np.empty((cap,3,L,2));roles=np.empty((cap,3),np.int32);outage=np.empty(cap,np.int32)
            meta=np.zeros(5,np.int32);diag=np.zeros(3*cap+3)
            args=(dims,par,self.table,sim.params,arr(s.bodies),arr(s.R),arr(s.additive),np.ascontiguousarray(s.sex,dtype=np.int32),
                  np.ascontiguousarray(age,dtype=np.int32),z,self.life.history,supply,t,y,end,endR,G,roles,outage,meta,diag)
            assert len(args)==21
            status=self.dll.ages(*(x.ctypes.data for x in args),int(seed))
            if status==-12:cap*=2;continue
            break
        if status:raise RuntimeError(('age model',status))
        p,lost,minn,nrows,gone=map(int,meta)
        if nrows!=len(t) or np.any(y[:,len(AGE_REPORT):].sum(axis=1)!=y[:,0]):raise ValueError('rows')
        p1=Patch(end[:p].copy(),endR,G[:p].copy(),roles[:p,2].copy())
        final=Cohort(p1,outage[:p].copy())
        sim.check(p1.bodies)
        if np.any(endR<0) or not np.isfinite(endR).all():raise ArithmeticError('resources')
        work,born,kept=map(int,diag[-3:])
        assert n+born+kept==work+p
        return Follow(final,y,lost,gone,minn,work,born,kept,len(u) if lost<0 else lost,roles[:p,:2].copy(),diag[:-3].reshape(3,-1)[:,:n].copy())
def audit_first(model,p,k,food):
    from scipy.interpolate import RegularGridInterpolator
    # Absorbing patch. Neither state is advanced after the last consumer is gone.
    if not p.n:return np.empty((3,0)),p.p.R.copy()
    m=model.m;life=model.life
    data=np.empty((p.n,m.width))
    for g,i in enumerate(model.table):
        which=p.age==g
        interp=RegularGridInterpolator(m.mesh,i.reshape(*m.shape,-1))
        data[which]=interp(p.p.bodies[which])
    hist=life.history[p.age]
    e=hist[:,1];s=p.p.R
    b=m.m;w=m.w
    nq=b.G*b.n
    U=data[:,:nq];A=data[:,nq:2*nq]
    denom=1+w.interference*e.sum()/k+(A@s.ravel())/data[:,2*nq+1]
    h=(e/denom)@U/k
    lv=(s.ravel()*np.exp(-h)).reshape(s.shape)
    pay=A@(s.ravel()*safe_ratio(h))/denom
    ratio=pay/data[:,2*nq]
    rel=(1-e)*hist[:,5]+e*ratio
    surv=-np.expm1(hist[:,2]*rel**hist[:,4])*(p.age<len(life.nodes)-1)
    fec=hist[:,3]*rel**w.selection
    assert pay@e/k<=(s-lv).sum()+1e-12
    newR=(1-w.immigration)*(lv*b.growth/(1.+b.k*lv.sum(axis=1)/food)[:,None])@b.T[3]+w.immigration*food[:,None]*b.src[None,:]
    return np.stack([fec,surv,ratio]),newR
def check():
    for l in [Life(),Life(growth='NoXM'),Life(juvenile_relief=0.)]:
        q=Overlap(Individuals(shape=(17,9,9)),l)
        u=Scheme()
        k=100
        p=q.initial(k,843,u)
        pre,a,b=schedule(q.m,.735,round(70*l.gen),pre=round(100*l.gen),h=round(160*l.gen))
        x=q.travel(p,pre,[0,len(pre)],k,2507,u)
        y=q.travel(x.end,b,[0,len(b)],k,9117,u)
        z=q.travel(p,pre[:1],[1],k,2507,u)
        o,s=audit_first(q,p,k,pre[0])
        print(l.growth,l.juvenile_relief,l.nodes.round(2),l.fractions.round(2),l.gen,x.end.n,y.end.n,np.max(abs(z.audit-o)),np.max(abs(z.end.p.R-s)))
if __name__=='__main__':check()