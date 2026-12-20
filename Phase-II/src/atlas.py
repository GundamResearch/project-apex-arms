"""AD. Split identical founding populations across finite food histories.
Resident dynamics evaluated directly, with optional reallocations.
"""
import os,sys
import pandas as pd
import numpy as np
from io_apex import OUT,utc,put,get,sha
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from dataclasses import dataclass,replace,asdict
from time import perf_counter
from lineages import MEAS,REPORT,Scheme,make_seed,Patch,Factorization,basis,designs,BASELINE,World,forcing,envelope,has_simd,lib,addon
from limb_budget import Budget,charged,payment,direct,direct_lib,M0
from texture import profiles,TILES,PRE
DEST=OUT/'atlas'
SEED=409418267
GROUP_SEEDS=[768891173+2003*j for j in range(8)]
FS=(.25,.40,.50,.65,.735,.80,.875,.95)
SHARE=(.50,.735,.875)
ARMS=('base','down','up')
INPUTS=['fixed']+[z+'_'+s for z in ('plus','minus') for s in ('order','reverse','inside','average')]
MEASURE=['N','x','h','z','relative_kg','sd','a_x','a_h','a_z','edge','edge_x','R','large_stock']
OBS=[REPORT.index(k) for k in MEASURE]
WIDTH=8
STEPS=(0,40,160,600)
@dataclass(frozen=True)
class Set:
    world:int
    w:World
    f:float
    n:int
    variant:str='reference'
    budget:Budget=Budget()
    spread:bool=False
    new_ratio:float=.001
    steps:int=36
    histories:tuple=('fixed',)
    @property
    def join(self):return TILES*self.steps
    def save(self):return self.world==-1
    def times(self):return np.r_[0,1,PRE+np.arange(TILES+1)*self.steps,PRE+self.join+np.array(STEPS[1:])]
    def row(self):return dict(world=self.world,f=self.f,n=self.n,variant=self.variant,bin_length=self.steps)
@lru_cache(maxsize=1)
def design():
    cases=[]
    for f in FS:
        c=Set(-1,BASELINE,f,144)
        cases.append(replace(c,histories=tuple(INPUTS)))
        for label,b in [('torso',Budget(5/3,trunk=1.)),('thigh',Budget(5/3,thigh=1.,trunk=1.))]:
            cases.append(replace(c,variant=label,budget=b))
        if f in SHARE:
            cases.extend([replace(c,variant='spread',spread=True),replace(c,variant='slow',new_ratio=.0001),
                          replace(c,variant='fast',new_ratio=.01)])
            for k,n in [(6,96),(216,48)]:
                cases.append(replace(c,variant='tempo',steps=k,n=n,histories=('fixed','plus_order','plus_reverse','plus_inside')))
    for j,seed in enumerate(GROUP_SEEDS):
        for i,w in enumerate(envelope(2,seed)):
            for f in SHARE:cases.append(Set(4*j+i,w,f,48,'transfer'))
    return cases
@lru_cache(maxsize=4)
def prepare(c):
    a=Factorization(basis(c.w,designs()['log']))
    b=a.bounds('local')
    t=[a.t,.9*b.upper+.1*a.t,.9*b.lower+.1*a.t]
    modes=[direct(a,v) if c.budget==Budget() else charged(a,v,c.budget) for v in t]
    prefix=forcing(modes[0].m,c.f,PRE)
    plan=profiles(c.f,'log')
    schedule=[np.repeat(c.w.stock*plan[k],c.steps,axis=0) for k in c.histories]
    np.testing.assert_allclose(prefix[0],schedule[0][0],rtol=1.e-11)
    return modes,prefix,schedule,np.tile(prefix,(6,1))
def pathname(i,first):
    path=DEST/f'course_{i:03d}_{first:04d}'
    return path.with_suffix('.npz'),path.with_suffix('.json')
def seed(c,r,*suffix):
    return make_seed(SEED,c.world+1,int(1000*c.f+.5),r,*suffix)
def prefix_run(c,r,k,pre=None):
    modes,prefix,_,_=prepare(c)
    rule=Scheme(new_ratio=c.new_ratio)
    q=modes[k]
    init=q.initial(100,seed(c,r,0),rule if c.spread else replace(rule,initial=0.,residual=0.))
    start=Patch(init.bodies,.78*prefix[0,:,None]*q.m.m.src,init.additive,init.sex)
    if pre is None:
        pre=q.travel(start,prefix[:1],[0,1],100,seed(c,r,1),rule)
    else:assert not c.spread
    t=q.travel(pre.end,prefix[1:],[PRE-1],100,seed(c,r,2,k),rule)
    return pre,t
def branch(c,i,r,k,h,p):
    modes,_,supply,tail=prepare(c)
    q=modes[k];rule=Scheme(new_ratio=c.new_ratio)
    j=INPUTS.index(c.histories[h])
    d=q.travel(p.end,supply[h],np.arange(1,TILES+1)*c.steps,100,seed(c,r,3,i,k,j),rule)
    y=q.travel(d.end,tail,STEPS[1:],100,seed(c,r,4,i,k,j),rule)
    return d,y
def meta(row,first):
    cycles,work=0,0
    minimum=min(t.minimum for t in row)
    loss,unpaired=-1,-1
    time=0
    for take,t in zip(first,row):
        if take:cycles+=t.cycles;work+=t.work
        if t.extinct>=0 and loss<0:loss=time+t.extinct
        if t.reproductive_loss>=0 and unpaired<0:unpaired=time+t.reproductive_loss
        time+=t.cycles
    return [cycles,work,minimum,loss,unpaired]
def run(job):
    i,first=job
    c=design()[i]
    f,g=pathname(i,first)
    if f.exists() and g.exists() and get(g)['sha']==sha(f):return
    start=perf_counter()
    histories=len(c.histories)
    v=np.empty((WIDTH,3,histories,len(c.times()),len(OBS)))
    diag=np.empty((WIDTH,3,histories,5),dtype=np.int64)
    bodies=[]
    for l in range(WIDTH):
        r=l+first
        a=None
        for k in range(3):
            a,p=prefix_run(c,r,k,None if c.spread else a)
            for h in range(histories):
                d,y=branch(c,i,r,k,h,p)
                trips=(a,p,d,y)
                v[l,k,h]=np.concatenate([t.obs[:,OBS] for t in trips])
                diag[l,k,h]=meta(trips,[(c.spread or k==0) and h==0,h==0,True,True])
                if c.save():bodies.append(d.end.bodies)
    if not c.spread:np.testing.assert_allclose(v[:,:,:,:2],np.broadcast_to(v[:,:1,:1,:2],v[:,:,:,:2].shape),equal_nan=True)
    np.testing.assert_array_equal(v[:,:,:,-1,0]>0,diag[:,:,:,3]<0)
    counts=np.cumsum([0,*[len(x) for x in bodies]])
    y=np.concatenate(bodies) if bodies else np.empty((0,3))
    if bodies:np.testing.assert_array_equal(np.diff(counts),v[:,:,:,-4,0].ravel())
    tmp=f.with_suffix('.tmp')
    with tmp.open('wb') as z:np.savez_compressed(z,snap=v,diag=diag,bodies=y,offset=counts)
    tmp.replace(f)
    put(g,dict(cost=perf_counter()-start,sha=sha(f),done=utc()))
def read(i):
    c=design()[i];parts=[]
    for first in range(0,c.n,WIDTH):
        f,g=pathname(i,first);assert sha(f)==get(g)['sha']
        with np.load(f) as z:parts.append((z['snap'],z['diag']))
    return tuple(np.concatenate(u) for u in zip(*parts))
def animals(i,r,k,h):
    c=design()[i]
    if not c.save():raise ValueError('no specimens in this setting')
    f,g=pathname(i,r//WIDTH*WIDTH);assert sha(f)==get(g)['sha']
    with np.load(f) as z:
        p=((r%WIDTH)*3+k)*len(c.histories)+h
        a,b=z['offset'][p:p+2];y=z['bodies'][a:b]
        assert len(y)==z['snap'][r%WIDTH,k,h,-4,0]
        return y
def launch():
    DEST.mkdir(exist_ok=True)
    n=int(os.getenv('APEX_JOBS',16))
    t=perf_counter()
    direct_lib(has_simd());payment(has_simd());addon(has_simd());lib(has_simd())
    cases=design()
    rows=[asdict(c) for c in cases]
    jobs=[(i,j) for i,c in enumerate(cases) for j in range(0,c.n,WIDTH)]
    plan=dict(cases=rows,scrambles=GROUP_SEEDS,seed=SEED,inputs=INPUTS,arms=ARMS,out=MEASURE,diag=['updates','bodies','min_N','extinction','nonbreeding'],
              branches=sum(c.n*3*len(c.histories) for c in cases),starts=sum(c.n for c in cases),
              unique_founder_streams=sum(max(b.n for b in cases if (b.world,b.f)==pair) for pair in {(x.world,x.f) for x in cases}))
    if 'plan' in sys.argv:
        print(len(rows),len(jobs),plan['branches'],plan['starts'],plan['unique_founder_streams'])
        for c in cases:prepare(c)
        print('timing',time_note(cases[0]))
        return
    put(DEST/'plan.json',plan)
    with ProcessPoolExecutor(n) as pool:
        for i,_ in enumerate(pool.map(run,jobs),1):
            if i%8==0 or i==len(jobs):print(i,len(jobs),round(perf_counter()-t,2),flush=True)
    put(DEST/'clock.json',dict(wall=perf_counter()-t,done=utc(),workers=n))
def time_note(c):
    return [c.times()[0],c.times()[-4],c.times()[-1]]
if __name__=='__main__':launch()
