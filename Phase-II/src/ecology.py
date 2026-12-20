"""Finite-volume eco-evolutionary experiment. Units: one reference food demand and
one reference consumer count per patch per update. All ecological coefficients
are hypotheses. No nesting of calendar years into a simulation update.
"""
from dataclasses import dataclass,asdict,replace
import numpy as np
import math
from typing import NamedTuple
from functools import lru_cache
from scipy.special import expit,ndtr
from mechanics import M0,H0,F0,D0,DISTAL,I0,metrics
@dataclass(frozen=True)
class Box:
    nx:int=18
    nh:int=9
    nz:int=9
    nd:int=9
    lo:float=-1.5
    hi:float=.75
    halfhead:float=.27
    halfleg:float=.18
    def shape(self):return (self.nx,self.nh,self.nz)
    def bounds(self):return ((self.lo,self.hi),(-self.halfhead,self.halfhead),(-self.halfleg,self.halfleg),(0.,1.))
    def widths(self):return [(r-l)/n for (l,r),n in zip(self.bounds(),(*self.shape(),self.nd))]
    def mesh(self):
        return [np.linspace(l+h/2,r-h/2,n) for (l,r),n,h in zip(self.bounds(),(*self.shape(),self.nd),self.widths())]
@dataclass(frozen=True)
class World:
    # Supply limits. Environmental driver shifts log odds of large food.
    stock:float=10.
    heavy:float=.60
    renewalS:float=1.15
    renewalL:float=.80
    immigration:float=.0006
    injury:float=.22
    # Defensive investment versus prey renewal
    cost:float=.52
    convex:float=2.
    defence:float=1.15
    # Feeding and demand
    attack:float=.64
    maxintake:float=3.2
    interference:float=.18
    carry:float=.67
    agile_mass:float=.105
    large_mass:float=.96
    search:float=.36
    turnslope:float=2.9
    biteslope:float=2.65
    jaw_offset:float=0.
    agile_offset:float=0.
    inc:float=.75
    travel:float=.35
    basal:float=.77
    head_eff:float=1.
    support_cost:float=.28
    survival:float=.30
    selection:float=1.
    # Mutation kernel SD per update. Trait diffusion proxies, no loci.
    sx:float=.039
    sh:float=.012
    sz:float=.008
    sd:float=.035
    # Structural alternatives
    distal:float=DISTAL
    balance:float=1.
    exp_bite:float=2/3
    turn_gain:float=1.
    shape:float=1. # shape of the soft limitation for ingestible fractions
    tail:float=0.
    heat:float=0.
    response:int=0
    speed_scale:float=2/3
class State(NamedTuple):
    P:np.ndarray
    R:np.ndarray
    def copy(self):return State(self.P.copy(),self.R.copy())
def normal(a,l,h,n):
    edges=np.linspace(a[0],a[1],n+1)
    vals=np.diff(ndtr((edges-l)/h))
    return vals/vals.sum()
def transition(n,width,sd):
    """Symmetric zero-flux walk. Match second moment within the grid, splitting for stability."""
    q=(sd/width)**2
    rep=max(1,int(np.ceil(q/.82)))
    k=q/rep/2
    T=np.eye(n)
    for i in range(1,n):
        T[i,i]-=k;T[i-1,i-1]-=k;T[i-1,i]+=k;T[i,i-1]+=k
    return np.linalg.matrix_power(T,rep)
@lru_cache(maxsize=12)
def anatomy(box,distal,balance,tail):
    a,b,c,d=box.mesh()
    x,h,z=[v.flatten() for v in np.meshgrid(a,b,c,indexing='ij')]
    values=metrics(x,h,z,distal=distal,balance=balance,tail=tail)
    return x,h,z,d,values
def channel(w,x,h,z,d,v):
    """Return vulnerability (per capita attack), edible fraction, food demand and handling cap."""
    # Smooth bounded rates, log odds in dimensionless mechanical ratios.
    r=np.exp(x)
    s=r**(1/3)
    leg=v['hip_m']/H0/s
    # Use relative bite and turning, not an absolute fracture or catch threshold.
    b=np.log(v['bite_N']/F0)+(w.exp_bite-2/3)*x+2*h*(w.head_eff-1)
    a=.7*w.turn_gain*np.log(v['turn_rel'])+.3*np.log(v['acc_rel'])
    # Driving food sizes apart increases their challenges in opposite directions.
    # Retain reference guild contrast even at nominal size ratios.
    mobile=a+w.agile_offset+.20*np.log(w.agile_mass/.105)
    hard=w.inc*b+(1-w.inc)*x+w.jaw_offset-(2/3)*np.log(w.large_mass/.96)
    stress=v['bend_rel'];support=v['support_rel']
    motion=v['cot_J_kg_m']/(90.284*(100*H0)**(-.77))
    cost=(1-w.travel)*r**w.basal+w.travel*r*motion*(.85+.15*v['swing_rel'])
    cost*=1+w.support_cost*(support**2-1)+w.injury*np.maximum(0.,stress-1)**2
    if np.any(cost<=0):raise ValueError('negative maintenance')
    # Search effort per unit time follows area explored. No direct reward for absolute size.
    encounter=w.attack*r**w.search*leg**.35
    challenge=w.defence*(d-.30)
    u=w.turnslope*(mobile[:,None]-challenge[None,:])
    vL=w.biteslope*(hard[:,None]-challenge[None,:])
    if w.response==0:
        pa,pb=expit(u),expit(vL)
    elif w.response==1:
        # Probabilistic threshold with normal noise. Same derivative at mid point.
        pa,pb=ndtr(u*np.sqrt(2*np.pi)/4),ndtr(vL*np.sqrt(2*np.pi)/4)
    elif w.response==2:
        # Multiple constraints per guild, success conditional on both mobility and control.
        pa=expit(u)*expit(2.0+b[:,None])
        pb=expit(vL)*expit(1.8+a[:,None]*2.)
    elif w.response in (3,4,5):
        # Cross-limitation: prey of either size present BOTH force and mobility demands.
        # Both requirements move with prey size. Defence acts on its main channel only.
        bS=w.inc*b+(1-w.inc)*x+w.jaw_offset-(2/3)*np.log(w.agile_mass/.96)
        aS=a+w.agile_offset+w.speed_scale*np.log(w.agile_mass/.105)
        aL=a+w.agile_offset+w.speed_scale*np.log(w.large_mass/.105)
        sigmoid=expit if w.response!=4 else (lambda x:ndtr(x*np.sqrt(2*np.pi)/4))
        pa=sigmoid(w.turnslope*(aS[:,None]-challenge))*sigmoid(w.biteslope*bS[:,None])
        pb=sigmoid(vL)*sigmoid(w.turnslope*aL[:,None])
        if w.response==5: # smooth minimum of force and agility instead of product
            def softmin(f,g):
                return (2./(f**(-6)+g**(-6)))**(1/6)
            pa=softmin(expit(w.turnslope*(aS[:,None]-challenge)),expit(w.biteslope*bS[:,None]))
            pb=softmin(expit(vL),expit(w.turnslope*aL[:,None]))
    else:raise ValueError('response family')
    # Equal encounter cross-section per unit biomass removed. Prey mass cancels
    # between individuals encountered at fixed biomass and biomass per loss.
    strike=np.concatenate((pa,pb),axis=1)*encounter[:,None]
    mass=np.array([w.agile_mass,w.large_mass])
    use=(1+(mass[None,:]/(w.carry*r[:,None]))**(3*w.shape))**(-1/(3*w.shape))
    intake_cap=w.maxintake*r**.90
    return strike,use,cost,intake_cap
def driver(w,u=0.,total=1.):
    f=expit(np.log(w.heavy/(1-w.heavy))+u)
    return w.stock*total*np.stack([1-f,f],axis=-1)
def safe_ratio(v):
    # (1 - exp(-v))/v is well conditioned including the exact zero limit
    return np.divide(-np.expm1(-v),v,out=np.ones_like(v),where=v>0)
class System:
    def __init__(self,w=World(),box=Box()):
        self.w=w;self.box=box;self.n=box.nd;self.N=np.prod(box.shape())
        self.x,self.h,self.z,self.d,self.v=anatomy(box,w.distal,w.balance,w.tail)
        self.strike,self.use,self.cost,self.cap=channel(w,self.x,self.h,self.z,self.d,self.v)
        self.rawuse=self.strike*np.repeat(self.use,self.n,axis=1)
        self.T=[transition(n,q,sd) for n,q,sd in zip((*box.shape(),self.n),box.widths(),[w.sx,w.sh,w.sz,w.sd])]
        self.src=normal((0.,1.),.30,.125,box.nd)
        self.rate=np.array([w.renewalS,w.renewalL])
        self.growth=np.exp(self.rate[:,None]-w.cost*self.d[None,:]**w.convex)
        self.k=np.expm1(self.rate)
        self.basal=driver(w)
        self.metrics=dict(x=self.x,h=self.h,z=self.z,**self.v)
    def initial(self,means=(0.,0.,0.),std=(.12,.045,.032),density=.60,stock=.78):
        parts=[normal(b,m,s,n) for b,m,s,n in zip(self.box.bounds(),means,std,self.box.shape())]
        p=density*np.einsum('i,j,k->ijk',*parts).ravel()
        rr=stock*self.basal[:,None]*self.src
        return State(p,rr)
    def diffuse(self,p):
        u=p.reshape(self.box.shape())
        u=(self.T[0]@u.reshape(self.box.nx,-1)).reshape(u.shape)
        u=self.T[1]@u
        return (u@self.T[2]).ravel()
    def advance(self,state,u=0.,total=1.,mode='coupled',audit=False):
        P,B=state
        K=driver(self.w,u,total)
        return self.step_K(P,B,K,mode=mode,audit=audit)
    def step_K(self,P,B,K,mode='coupled',audit=False):
        w=self.w
        external=mode in ('prescribed','product','neutral')
        if external:B=K[:,None]*self.src
        # Type-II response based on energy potentially ingestible, with interference.
        denom=1+(self.rawuse@B.ravel())/self.cap
        if not external:denom+=w.interference*P.sum()
        hazard=(P/denom)@self.strike if not external else np.zeros(B.size)
        survival=np.exp(-hazard)
        survive=(B.ravel()*survival).reshape(B.shape)
        accessible=safe_ratio(hazard)*B.ravel()
        credit=self.rawuse@accessible/denom
        rel=credit/self.cost
        fitness=w.survival+(1-w.survival)*rel**w.selection
        q=P*fitness if mode!='neutral' else P
        newP=self.diffuse(q) if mode not in ('product','no_new') else q
        if external:newP*=P.sum()/newP.sum()
        if external:
            newB=B
        else:
            offspring=survive*self.growth/(1+self.k*survive.sum(1)/K)[:,None]
            newB=offspring@self.T[3] if mode!='no_new_defence' else offspring
            newB=(1-w.immigration)*newB+w.immigration*K[:,None]*self.src
            if mode=='fixed_defence':newB=newB.sum(1)[:,None]*self.src
            if mode=='frozen_predator':newP=newP.sum()*(P/P.sum())
        a=State(newP,newB)
        if audit:
            removed=B-survive
            raw=P@(self.strike@accessible/denom)
            return a,dict(removed=float(removed.sum()),debited=float(raw),credited=float(P@credit),
                min_fitness=float(fitness.min()),max_fitness=float(fitness.max()),diffusion_error=float(newP.sum()-q.sum()))
        return a
    def stats(self,state):
        P,R=state
        p=P/P.sum()
        G=R.sum(axis=1)
        row=dict(number=P.sum(),food_S=G[0],food_L=G[1],def_S=(R[0]@self.d)/G[0],def_L=(R[1]@self.d)/G[1])
        row.update({k:p@v for k,v in self.metrics.items()})
        row['sd_x']=math.sqrt(p@((self.x-row['x'])**2))
        row['sd_h']=math.sqrt(p@((self.h-row['h'])**2))
        row['sd_z']=math.sqrt(p@((self.z-row['z'])**2))
        for j,k in enumerate(['x','h','z']):
            hist=p.reshape(self.box.shape()).sum(axis=tuple(k for k in range(3) if k!=j))
            row[k+'_lo']=hist[0];row[k+'_hi']=hist[-1]
        return row
    def run(self,sequence,state=None,mode='coupled'):
        s=self.initial() if state is None else state.copy()
        for v in sequence:
            if isinstance(v,tuple):s=self.advance(s,*v,mode=mode)
            else:s=self.advance(s,v,mode=mode)
        return s
def paired(m,L=80,H=120,amp=1.4,burn=80,mode='coupled'):
    a=m.run([0.]*burn,mode=mode)
    p=m.run([-amp]*L+[amp]*L,a,mode)
    q=m.run([amp]*L+[-amp]*L,a,mode)
    for i in range(H+1):
        yield i,m.stats(p),m.stats(q)
        if i==H:break
        p=m.advance(p,mode=mode);q=m.advance(q,mode=mode)
if __name__=='__main__':
    import time
    s=System()
    a=s.initial();tt=time.perf_counter()
    for i in range(1001):
        if i in [0,1,5,25,80,160,320,640,1000]:
            st=s.stats(a)
            print(i,' '.join(f'{k} {st[k]:.3f}' for k in ('number','food_S','food_L','def_S','def_L','x','h','z','x_lo','h_hi','z_hi')))
        a=s.advance(a)
    print('elapsed',time.perf_counter()-tt)
    for i,U,V in paired(s,H=500):
        if i in [0,5,25,80,160,240,320,400,500]:
            print(i,' '.join(f'{k} {U[k]-V[k]:+.5f}' for k in ('x','h','z','number','def_S','def_L')))
