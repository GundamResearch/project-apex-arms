"""AO. Frozen forward comparisons, fresh keyed streams, continuous phenotypes."""
from probe_trial import (STEPS,MEAS,OBS,UNIT,REPORT,Scheme,Patch,Factorization,basis,designs,World,BASELINE,envelope,
    GRID,components,make_seed,forcing,has_simd,direct,direct_lib,engine_i,library,law,slopes,measure,lib,M0)
from hidden import Hidden,engine,hidden_lib,collect_shapes,components_3
from io_apex import *
from dataclasses import dataclass,asdict,replace
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import numpy as np,pandas as pd
import os,sys
from functools import lru_cache
DEST=OUT/'curvature'
MASTER=795524399
SEEDS=[559527683+2003*i for i in range(8)]
@dataclass(frozen=True)
class Axes(Scheme):
    mask:tuple=(1.,1.,1.)
    def scales(self):
        return tuple(v*np.asarray(self.mask) for v in super().scales())
@dataclass(frozen=True)
class Plan:
    family:str
    n:int
    f:float=.80
    k:int=1
    eta:float=.90
    w:World=BASELINE
    world:int=-1
    rule:Axes=Axes()
    spread:bool=False
    def arms(self):
        if self.family=='main':return ('minus','plus','reach_minus','reach_plus','center')
        if self.family=='skew':return ('low','high')
        if self.family in ('close','two'):return ('down','up')
        return ('minus','plus')
    def save(self):return self.family=='main'
    def tag(self):return dict(family=self.family,n=self.n,world=self.world,f=self.f,k=self.k,eta=self.eta,spread=int(self.spread),
             rate=self.rule.new_ratio,mask=''.join(str(int(j)) for j in self.rule.mask))
@lru_cache(maxsize=1)
def settings():
    z=[Plan('main',2048)]
    for key,f in [('two',.80),('two',.79),('close',.80)]:z.append(Plan(key,2048,f,k=0))
    z.extend(Plan('length',1024,k=k) for k in (2,3,5))
    z.extend(Plan('supply',512,f) for f in (.735,.76,.78,.79,.81,.82,.84,.875))
    z.extend(Plan('amplitude',512,eta=e) for e in (.25,.5,.75,.975))
    z.extend(Plan('mask',512,rule=Axes(mask=tuple(map(float,s)))) for s in ('100','110','101','011'))
    z.append(Plan('varied',512,spread=True))
    z.extend(Plan('rate',512,rule=Axes(new_ratio=r)) for r in (.0001,.01))
    z.extend(Plan('skew',1024,f,k=1,eta=.8) for f in (.735,.80))
    for b,s in enumerate(SEEDS):
        for l,w in enumerate(envelope(2,s)):
            a=Factorization(basis(w,designs()['log']))
            c,u,v=components(a)
            opt=GRID[np.argmin(abs(c+.5*(u+v)))]
            for key,f in [('fixed',.8),('targeted',opt)]:z.append(Plan(key,128,float(f),world=b*4+l,w=w))
    return z
def curves(c,arm,a):
    if c.family=='skew':return Hidden(.25,.25,arm)
    if c.family in ('close','two'):return law(a,c.family,c.eta,arm)
    signs={'minus':(-1,-1),'plus':(1,1),'center':(0,0),'reach_minus':(-1,1),'reach_plus':(1,-1)}
    return tuple((np.zeros(c.k),v*c.eta) for v in signs[arm])
@lru_cache(maxsize=2)
def prepare(c):
    a=Factorization(basis(c.w,designs()['log']))
    q=direct(a,a.t);seq=forcing(q.m,c.f,STEPS[-1])
    j=np.argmin(abs(GRID-c.f))
    _,s,_,n=collect_shapes(a.m)
    if abs(GRID[j]-c.f)>=1.e-11:
        # AO amendment 1. The predeclared .875 supply is not a grid member.
        # Evaluate its source gradient directly, leaving the supply unchanged.
        raw,N=a.inputs(c.f)
        j=0;s=raw.reshape(1,a.m.G,a.m.n);n=np.array([N])
    np.testing.assert_allclose(s[j],.78*seq[0,:,None]*q.m.m.src,atol=1.e-12)
    C,W,U,V=components_3(a,s,n)
    A=W@(-np.expm1(-a.t))
    B=W@(-np.expm1(a.t-a.s))
    sims=[];sl=[];point=[]
    for arm in c.arms():
        ch=curves(c,arm,a)
        if isinstance(ch,Hidden):sim=engine(a,ch);p,r=.75,.75
        else:sim=engine_i(a,ch);p,r=slopes(ch)
        sims.append(sim)
        sl.append(C[j]+U*A[j]*p+V*B[j]*r)
        point.append(sim.m.evaluate(np.zeros((1,3))))
    assert np.max(abs(np.array(point)-point[0]))<1.e-12
    if c.k:np.testing.assert_allclose(sl,np.broadcast_to(sl[0],(len(sl),3)),atol=1.e-12)
    return q,sims,seq,np.array(sl)
def path(i,r):
    p=DEST/f'path_{i:03d}_{r:04d}'
    return p.with_suffix('.npz'),p.with_suffix('.json')
def job(args):
    i,first=args
    f,j=path(*args)
    if f.exists() and j.exists() and get(j)['sha']==sha(f):return
    t0=perf_counter()
    c=settings()[i]
    q,sims,seq,g=prepare(c)
    rows=[];costs=[];samples=[]
    for r in range(first,first+UNIT):
        rule=c.rule
        seed=lambda *v:make_seed(MASTER,c.world+1,r,*v)
        z=q.initial(100,seed(0),rule if c.spread else replace(rule,initial=0.,residual=0.))
        p=Patch(z.bodies,.78*seq[0,:,None]*q.m.m.src,z.additive,z.sex)
        if c.spread:t=0;work=0
        else:
            assert np.max(abs(p.bodies))<1.e-14
            pre=q.travel(p,seq[:1],[1],100,seed(1),rule)
            p=pre.end;t=1;work=pre.work
        for k,sim in enumerate(sims):
            y=sim.travel(p,seq[t:],np.array(STEPS)-t,100,seed(2,i,k),rule)
            rows.append(y.obs[:,OBS])
            costs.append([y.cycles+int(t and k==0),work+y.work,t+y.extinct if y.extinct>=0 else -1,y.minimum])
            if c.save():samples.append(y.end.bodies)
            work=0
    v=np.stack(rows).reshape(UNIT,len(sims),len(STEPS),len(OBS))
    if not c.spread:np.testing.assert_allclose(v[:,:,0],np.broadcast_to(v[:,:1,0],v[:,:,0].shape),equal_nan=True)
    dg=np.array(costs,dtype=np.int64).reshape(UNIT,len(sims),4)
    np.testing.assert_array_equal(v[:,:,-1,0]>0,dg[:,:,2]<0)
    for k,m in enumerate(c.rule.mask):
        if not m:assert np.nanmax(abs(v[:,:,:,1+k]))<1.e-10
    tmp=f.with_suffix('.tmp')
    with tmp.open('wb') as h:np.savez_compressed(h,values=v,diag=dg,bodies=np.concatenate(samples) if samples else np.empty((0,3)),
         offset=np.cumsum([0,*[len(x) for x in samples]]))
    tmp.replace(f)
    put(j,dict(sha=sha(f),elapsed=perf_counter()-t0,rates=g.tolist(),done=utc()))
def animals(r,k):
    f,j=path(0,r//UNIT*UNIT);assert sha(f)==get(j)['sha']
    t=r%UNIT*len(settings()[0].arms())+k
    with np.load(f) as h:
        a,b=h['offset'][t:t+2]
        v=h['bodies'][a:b].copy()
        assert len(v)==h['values'][r%UNIT,k,-1,0]
        return v
def read(i):
    c=settings()[i];parts=[];d=[]
    for r in range(0,c.n,UNIT):
        f,j=path(i,r);q=get(j);assert q['sha']==sha(f)
        d.append(q['rates'])
        with np.load(f) as y:parts.append((y['values'],y['diag']))
    np.testing.assert_allclose(d,np.broadcast_to(d[0],np.shape(d)),atol=1.e-12)
    return *[np.concatenate(v) for v in zip(*parts)],np.array(d[0])
def start():
    DEST.mkdir(exist_ok=True)
    start=perf_counter();cases=settings()
    n=int(os.getenv('APEX_JOBS',12))
    library(has_simd());hidden_lib(has_simd());direct_lib(has_simd());lib(has_simd())
    jobs=[(i,r) for i,c in enumerate(cases) for r in range(0,c.n,UNIT)]
    put(DEST/'plan.json',dict(cases=[asdict(c) for c in cases],seed=MASTER,scrambles=SEEDS,out=MEAS,obs=OBS,
        diag=['updates','work','extinction','minimum'],results=STEPS,planned=sum(c.n*len(c.arms()) for c in cases)))
    print(len(cases),len(jobs),sum(c.n*len(c.arms()) for c in cases),flush=True)
    with ProcessPoolExecutor(n) as pool:
        for i,_ in enumerate(pool.map(job,jobs),1):
            if i%8==0 or i==len(jobs):print(i,len(jobs),round(perf_counter()-start,1),flush=True)
    put(DEST/'clock.json',dict(workers=n,elapsed=perf_counter()-start,done=utc()))
if __name__=='__main__':start()
