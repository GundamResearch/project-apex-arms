"""Generalized population map. Adds multiple resource sizes, exact counterfactual
order controls and four-component history transplants to the development model.
"""
from ecology import World,Box,State,System,expit,ndtr,driver,safe_ratio,normal
from dataclasses import dataclass,replace
import numpy as np
import itertools
from collections import OrderedDict
from math import factorial
from mechanics import M0,F0,DISTAL,H0
from scipy.optimize import brentq
from functools import lru_cache
STANDARD=Box(32,16,16,8,-2.75,1.25,.48,.32)
BASELINE=World(response=3,heavy=.76)
COARSE=Box(24,12,12,8,-2.75,1.25,.48,.32)
@dataclass(frozen=True)
class Food:
    bins:int=2
    bridge:float=0.
    moment:str='log'
    armour:str='split'
    def __post_init__(self):
        assert self.bins>=2 and self.moment in ('log','linear') and self.armour in ('both','split','bias')
        if self.bins>2:assert 0<self.bridge<=1
        if self.bins==2:assert self.bridge==0
@lru_cache(maxsize=2048)
def supply(w,food,driver_value=0.,total=1.):
    end=driver(w,driver_value,total)
    if food.bins==2:return end
    u=np.linspace(0,1,food.bins)
    m=w.agile_mass*(w.large_mass/w.agile_mass)**u
    z=u if food.moment=='log' else (m-m[0])/(m[-1]-m[0])
    target=end[1]/end.sum()
    def weights(c):
        a=c*z
        p=np.exp(a-a.max())
        return p/p.sum()
    rate=brentq(lambda c:weights(c)@z-target,-2048,2048,xtol=1.e-13)
    raw=weights(rate)*end.sum()*food.bridge
    raw[[0,-1]]+=(1-food.bridge)*end
    assert abs(raw@z-end[1])<1.e-9 and abs(raw.sum()-end.sum())<1.e-9
    return raw
def resources(w,f,x,h,z,d,v):
    """Same force and agility demands for food anywhere on a log-size continuum."""
    q=np.linspace(0.,1.,f.bins)
    masses=w.agile_mass*(w.large_mass/w.agile_mass)**q
    r=np.exp(x);leg=v['hip_m']/H0/r**(1/3)
    a=w.turn_gain*.70*np.log(v['turn_rel'])+.30*np.log(v['acc_rel'])
    b=np.log(v['bite_N']/F0)+(w.exp_bite-2/3)*x+2*h*(w.head_eff-1)
    body=w.inc*b+(1-w.inc)*x
    curve=w.defence*(d-.30)
    k=np.empty((len(x),len(q),len(d)))
    func=expit if w.response!=4 else (lambda t:ndtr(t*(np.sqrt(2*np.pi)/4)))
    for j,(xi,m) in enumerate(zip(q,masses)):
        penalty_a,penalty_b=(1-xi,xi) if f.armour=='split' else ((1.,1.) if f.armour=='both' else (float(xi<.5),float(xi>=.5)))
        aa=w.turnslope*(a[:,None]+w.agile_offset+w.speed_scale*np.log(m/.105)-curve*penalty_a)
        bb=w.biteslope*(body[:,None]+w.jaw_offset-(2/3)*np.log(m/.96)-curve*penalty_b)
        if w.response==5:k[:,j]=(2./(expit(aa)**(-6)+expit(bb)**(-6)))**(1/6)
        else:k[:,j]=func(aa)*func(bb)
    k*=(w.attack*r**w.search*leg**.35)[:,None,None]
    use=(1+(masses[None,:]/(w.carry*r[:,None]))**(3*w.shape))**(-1/(3*w.shape))
    return k.reshape(len(x),-1),use,masses
MODES=OrderedDict(coupled=0,fixed_defence=1,prescribed=2,product=3,neutral=4,no_new=5,no_new_defence=6,frozen_predator=7)
class Population(System):
    def __init__(self,w=BASELINE,box=STANDARD,food=Food()):
        super().__init__(w,box)
        self.food=food
        self.G=food.bins
        self.basal=supply(w,food)
        self.mass_grid=box.mesh()[0]
        if w.response in (3,4,5):
            k,use,m=resources(w,food,self.x,self.h,self.z,self.d,self.v)
            if food==Food():
                assert np.allclose(k,self.strike,rtol=5.e-12,atol=5.e-14)
            self.strike=k;self.use=use;self.masses=m
            self.rawuse=k*np.repeat(use,self.n,axis=1)
        else:
            assert food==Food()
            self.masses=np.array([w.agile_mass,w.large_mass])
        self.rate=np.linspace(w.renewalS,w.renewalL,self.G)
        self.k=np.expm1(self.rate)
        self.growth=np.exp(self.rate[:,None]-w.cost*self.d[None,:]**w.convex)
        if w.heat:self.cost*=1+w.heat*np.maximum(0.,np.exp(self.x/3)-1)**2
    def advance(self,state,u=0.,total=1.,mode='coupled',audit=False):
        assert mode in MODES
        return self.step_K(*state,self.K(u,total),mode,audit)
    def K(self,u=0.,total=1.):
        return supply(self.w,self.food,float(u),float(total))
    def stats(self,state):
        a=super().stats(state)
        P,R=state
        p=P/P.sum();pop=p.reshape(self.box.shape()).sum(axis=(1,2))
        w=R.sum(1);zz=w.sum()
        a.update(food_L=w[-1],food_total=zz,def_L=R[-1]@self.d/w[-1],log_food=w@np.log(self.masses)/zz,small_share=p[self.x<np.log(.5)].sum())
        return a
    def efficiency(self,state):
        P,B=state
        denom=1+self.rawuse@B.ravel()/self.cap+self.w.interference*P.sum()
        hz=(P/denom)@self.strike
        accessible=(safe_ratio(hz)*B.ravel()).reshape(self.G,-1)
        credit=np.einsum('igd,gd->ig',self.rawuse.reshape(self.N,self.G,self.n),accessible)/denom[:,None]
        return credit,credit.sum(1)/self.cost
def cross(a,b,m):
    # m bit 0: consumer frequencies, bit 1: consumer density
    # m bit 2: guild stocks, bit 3: prey defence frequencies
    if m==0:return a.copy()
    if m==15:return b.copy()
    p,q=a.P,b.P;y,z=a.R,b.R
    t=q if m&1 else p
    s=z if m&8 else y
    v=z if m&4 else y
    assert s.min()>=0
    return State(t*((q if m&2 else p).sum()/t.sum()),s*(v.sum(1)/s.sum(1))[:,None])
def apportion(f):
    """Four Shapley contributions, for arbitrary arrays with masks on axis 0."""
    f=np.asarray(f)
    assert f.shape[0]==16
    allc=[]
    for j in range(4):
        s=0.
        for mask in range(16):
            if mask&(1<<j):continue
            k=mask.bit_count()
            s+=factorial(k)*factorial(3-k)/24*(f[mask|1<<j]-f[mask])
        allc.append(s)
    return np.stack(allc)
def by_size(m,state,k=np.log(.5)):
    """Exact log-mass gap partition. Use a fixed threshold to avoid outcome tuning."""
    p=state.P/state.P.sum()
    z=m.x<k
    left=p[z].sum();right=p[~z].sum()
    if min(left,right)<1.e-16:return np.array([left,np.nan,np.nan])
    return np.array([left,p[z]@m.x[z]/left,p[~z]@m.x[~z]/right])
def price(a,b):
    """Mean(b)-mean(a) = change in fractions plus within-part changes."""
    diff=b-a;mid=(a+b)*.5
    return np.array([diff[0]*(mid[1]-mid[2]),mid[0]*diff[1],(1-mid[0])*diff[2]])
def paths(amp=1.,L=70,pre=100,post=500):
    u=np.r_[np.zeros(pre),np.full(L,-amp),np.full(L,amp),np.zeros(post)]
    return u,-u
