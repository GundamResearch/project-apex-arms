"""Continuous adult-phenotype individuals with traceable parents.
Finite alternative implementation. See individuals.c and protocol/06_finite.md.
"""
from native import arr,has_simd
from counts import make_seed,compiled
from io_apex import *
from population import *
from mechanics import metrics
from ecology import channel
from functools import lru_cache
from typing import NamedTuple
import ctypes as C
import numpy as np
from dataclasses import dataclass,asdict,replace
from scipy.interpolate import RegularGridInterpolator
from scipy.special import ndtr,ndtri
class Flock(NamedTuple):
    bodies:np.ndarray  # rows x,h,z
    R:np.ndarray
@dataclass(frozen=True)
class Inheritance:
    kind:str='clone'
    rho:float=0.
    segregation:float=0.
    overlap:bool=False
    mutation:float=1.
    def __post_init__(self):
        assert self.kind in RULES
        assert self.segregation>=0. and self.mutation>=0.
        assert (0.<self.rho<1.) if self.kind=='rank' else self.rho==0.
    def scatter(self,w):
        a=self.mutation*np.array([w.sx,w.sh,w.sz])
        b=self.segregation*np.array([.12,.045,.032])/np.sqrt(2.)
        return np.hypot(a,b)
RULES=['clone','average','rank','mosaic']
MODELS={'clone':Inheritance(),'midparent':Inheritance('average',segregation=1.),
    'assorted':Inheritance('rank',rho=.95,segregation=1.),'mosaic':Inheritance('mosaic'),
    'weak_noise':Inheritance('average'),'strong_assortment':Inheritance('rank',rho=.99),
    'overlap':Inheritance(overlap=True),'overlap_mix':Inheritance('average',segregation=1.,overlap=True)}
COLUMNS=['N','x','sd','h','z','small','relative_kg','xmin','xmax','edge','R','large_stock','large_defence','extinction']
@dataclass
class Journey:
    end:Flock
    obs:np.ndarray
    extinct:int
    min_N:int
    work:int
    first_weights:np.ndarray
    trace:dict|None=None
@lru_cache(maxsize=3)
def lib(vector):
    if vector and not has_simd():raise ValueError('AVX-512 unavailable')
    x=compiled('continuous',['draws.h','individuals.c'],vector)
    x.lineage.argtypes=[C.c_void_p]*16+[C.c_uint64];x.lineage.restype=C.c_int
    x.evaluate_bodies.argtypes=[C.c_void_p]*5;x.evaluate_bodies.restype=None
    return x
def lookup_box(shape,support):
    nx,nh,nz=shape
    dx=(support.hi-support.lo)/(nx-1)
    return Box(nx,nh,nz,support.nd,support.lo-dx/2,support.hi+dx/2,support.halfhead*nh/(nh-1),support.halfleg*nz/(nz-1))
def reference_values(w,food,bodies,d):
    x,h,z=bodies.T
    v=metrics(x,h,z,distal=w.distal,balance=w.balance,tail=w.tail)
    _,_,cost,cap=channel(w,x,h,z,d,v)
    if w.heat:cost*=1+w.heat*np.maximum(0.,np.exp(x/3)-1)**2
    A,used,_=resources(w,food,x,h,z,d,v)
    E=A*np.repeat(used,len(d),axis=1)
    return np.column_stack([A,E,cost,cap,*[v[k] for k in ['bite_N','turn_rel','bend_rel','support_rel','cot_J_kg_m','hip_m']]])
def expected(w,z,mat,ms,foodK,overlap=False):
    # Independent vectorized reference for the first feeding event
    p,r=z
    n=len(p);q=r.size
    A=mat[:,:q];E=mat[:,q:2*q]
    den=1.0+w.interference*n/ms[0]+(E@r.ravel())/mat[:,2*q+1]
    h=(1./den)@A/ms[0]
    left=(r.ravel()*np.exp(-h)).reshape(r.shape)
    rel=(E@(r.ravel()*safe_ratio(h)))/(den*mat[:,2*q])
    q=(1-w.survival)*rel**w.selection+(0. if overlap else w.survival)
    m=ms[1]
    renewal=left*m.growth/(1.+m.k*left.sum(1)/foodK)[:,None]
    out=(1-w.immigration)*renewal@m.T[3]+w.immigration*foodK[:,None]*m.src[None,:]
    return q,out
class Individuals:
    def __init__(self,w=BASELINE,food=Food(),shape=(33,17,17),support=COARSE,vector=None,table=None):
        assert min(shape)>=3 and w.response in (3,4,5)
        if vector is None:vector=has_simd()
        self.dll=lib(vector);self.vector=vector
        self.shape=shape;self.box=support
        self.w=w;self.food=food
        self.bounds=arr(support.bounds()[:3])
        self.m=Population(w,lookup_box(shape,support),food)
        m=self.m
        self.mesh=m.box.mesh()[:3]
        np.testing.assert_allclose(np.array([[a[0],a[-1]] for a in self.mesh]),self.bounds)
        self.width=2*m.G*m.n+8
        if table is None:
            table=np.column_stack([m.strike,m.rawuse,m.cost,m.cap,*[m.v[k] for k in ['bite_N','turn_rel','bend_rel','support_rel','cot_J_kg_m','hip_m']]])
        self.table=arr(table)
        if self.table.shape!=(m.N,self.width) or self.table[:,:2*m.G*m.n+2].min()<=0.:raise ValueError('interpolation table')
        self.params=arr(np.r_[m.growth.ravel(),m.src,m.k,m.T[3].T.ravel()])
    def initial(self,scale,seed,means=(0.,0.,0.),std=(.12,.045,.032),n=None,fixed=False,stock=.78):
        n=int(np.rint(.6*scale)) if n is None else int(n)
        u=np.random.default_rng(seed)
        means=arr(means);std=arr(std)
        if fixed:bodies=np.broadcast_to(means,(n,3)).copy()
        else:
            lo,hi=ndtr((self.bounds.T-means)/std)
            bodies=means+std*ndtri(u.uniform(lo,hi,(n,3)))
        return Flock(bodies,stock*self.m.basal[:,None]*self.m.src)
    def evaluate(self,x,interpolation='native'):
        x=arr(x)
        self.check(x)
        if interpolation=='exact':return reference_values(self.w,self.food,x,self.m.d)
        if interpolation=='scipy':
            table=self.table.reshape(*self.shape,-1)
            return RegularGridInterpolator(self.mesh,table,bounds_error=False,fill_value=None)(x)
        dims,par=self.inputs(0,0,len(x),len(x),0,1.,Inheritance())
        q=np.empty((len(x),self.width))
        self.dll.evaluate_bodies(*(a.ctypes.data for a in (dims,par,self.table,x,q)))
        return q
    def check(self,x):
        if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all():raise ValueError('traits')
        if len(x) and ((x<self.bounds[:,0]-1.e-11)|(x>self.bounds[:,1]+1.e-11)).any():raise ValueError('domain')
    def inputs(self,length,nt,n,nmax,record,scale,rule):
        w=self.w
        dims=np.array([*self.shape,self.m.G,self.m.n,length,nt,n,nmax,RULES.index(rule.kind),int(rule.overlap),int(record>0),record],np.int32)
        pars=arr(np.r_[w.survival,w.selection,w.interference,w.immigration,rule.rho,scale,rule.scatter(w),self.bounds[:,0],self.bounds[:,1]])
        return dims,pars
    def travel(self,state,table,times,scale,seed,rule=Inheritance(),record=False):
        x=arr(state.bodies);r=arr(state.R)
        self.check(x)
        n=len(x)
        if scale<=0 or not np.isfinite(scale):raise ValueError('scale')
        if r.shape!=(self.m.G,self.m.n) or np.min(r)<0 or not np.all(np.isfinite(r)):raise ValueError('prey')
        table=arr(table)
        if table.ndim==1:table=np.stack([self.m.K(q) for q in table])
        if table.ndim!=2 or table.shape[1]!=self.m.G or not np.isfinite(table).all() or table.min()<=0:raise ValueError('supply')
        times=np.ascontiguousarray(times,dtype=np.int32)
        if times.ndim!=1 or (len(times)>0 and (times[0]<0 or times[-1]>len(table) or np.any(np.diff(times)<=0))):raise ValueError('times')
        if record and not np.array_equal(times,np.arange(len(table)+1)):raise ValueError('complete ancestry requires every step starting at 0')
        nmax=int(max(24*scale+128,n*2+128))
        capacity=int((len(times)+2)*max(8*scale,128)) if record else 0
        if nmax*self.width>2**29 or capacity>2**29:raise ValueError('working capacity')
        for attempt in range(4):
            dims,pars=self.inputs(len(table),len(times),n,nmax,capacity,scale,rule)
            stats=np.empty((len(times),len(COLUMNS)))
            last=np.empty((nmax,3));lastR=np.empty_like(r)
            meta=np.zeros(5,dtype=np.int32)
            frames=np.empty((capacity,3));parents=np.empty((capacity,3),np.int32)
            snapR=np.empty((len(times) if record else 0,*r.shape))
            diag=np.empty(nmax+1)
            args=[dims,pars,self.table,self.params,x,r,table,times,stats,last,lastR,meta,frames,parents,snapR,diag]
            code=self.dll.lineage(*(a.ctypes.data for a in args),int(seed))
            if code==-12:nmax*=2;continue
            if code==-13:capacity*=2;continue
            break
        if code!=0:raise ArithmeticError(('individual code',code))
        nq,lost,saved,minimum,cnt=map(int,meta)
        if cnt!=len(times):raise ValueError('trajectory incomplete')
        last=last[:nq].copy()
        self.check(last)
        if not np.isfinite(lastR).all() or lastR.min()<0:raise ValueError('prey error')
        tr=None
        if record:
            offsets=np.cumsum(np.r_[0,stats[:,0].astype(np.int64)])
            assert offsets[-1]==saved
            tr=dict(frame_offset=offsets,traits=frames[:saved].copy(),parents=parents[:saved].copy(),R=snapR)
        return Journey(Flock(last,lastR),stats,lost,minimum,int(diag[-1]),diag[:n].copy(),tr)
def validate_ancestry(sim,journey,mode):
    trace=journey.trace
    offsets=trace['frame_offset'];x=trace['traits'];parents=trace['parents']
    n=np.diff(offsets)
    assert len(x)==int(n.sum())
    assert np.all(parents[:n[0]]==-1)
    for j in range(1,len(n)):
        a=parents[offsets[j]:offsets[j+1]]
        assert np.all(a[:,0]>=0) and (a[:,:2]<n[j-1]).all()
        if mode.kind=='clone':assert np.all(a[:,1]==-1)
        else:assert np.all((a[:,1]>=0)|(a[:,2]==-2))
        old=a[:,2]==-2
        if old.any():
            assert mode.overlap
            np.testing.assert_array_equal(x[offsets[j]:offsets[j+1]][old],x[offsets[j-1]+a[old,0]])
    return int(len(x))
def check():
    import time
    for f in (Food(),Food(11,1.)):
        sim=Individuals(food=f)
        t=time.perf_counter()
        s=sim.initial(250,56781)
        seq=np.stack([sim.m.K(v) for v in paths(post=160)[0]])
        methods=[sim.evaluate(s.bodies,k) for k in ('native','scipy','exact')]
        np.testing.assert_allclose(*methods[:2],rtol=1e-12,atol=1e-14)
        print('native/scipy max',abs(methods[0]/methods[1]-1).max(),'exact',abs(methods[0]/methods[2]-1).max())
        for key,rule in MODELS.items():
            now=time.perf_counter()
            q=sim.travel(s,seq,np.arange(len(seq)+1),250,120941,rule,True)
            ok=validate_ancestry(sim,q,rule)
            q1=sim.travel(s,seq[:1],[1],250,120941,rule)
            ew,er=expected(sim.w,s,methods[0],(250,sim.m),seq[0],rule.overlap)
            np.testing.assert_allclose(q1.first_weights,ew,rtol=1.e-12,atol=1.e-13)
            np.testing.assert_allclose(q1.end.R,er,rtol=1.e-12,atol=1.e-13)
            print(key,f.bins,q.extinct,round(q.obs[-1,1],4),q.min_N,q.work,ok,round(time.perf_counter()-now,4),flush=True)
        print('elapsed',time.perf_counter()-t)
if __name__=='__main__':check()
