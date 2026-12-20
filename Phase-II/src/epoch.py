"""AH. Long horizon and boundary accounting for directly evaluated cohorts.
Past-year records only set the duration and texture of a scenario clock.
"""
import numpy as np
import pandas as pd
import os,sys,hashlib,ctypes as C
from dataclasses import dataclass,asdict,replace
from functools import lru_cache
from time import perf_counter
from io_apex import *
from hidden import Hidden,engine,direct,hidden_lib,Factorization,basis,designs,BASELINE,M0
from exact_body import WORK,cc,addon,has_simd,F0,direct_lib
from lineages import MEAS,REPORT,make_seed,Patch,Scheme,lib
from texture import profiles,TILES
DEST=OUT/'epochs'
SEED=529163647
# All per-bin observations are of the cohort after reproduction.
OBS=[REPORT.index(k) for k in MEAS]
TOTAL=['active','headcount','x','h','z','relative_kg','larger','longer','wider','edge','x2','x_min','x_max',
       'born','A_out_x','A_out_h','A_out_z','mirrored_x','mirrored_h','mirrored_z','first_A','first_mirror','first_small','first_large','first_edge']
def change(text,a,b):
    if text.count(a)!=1:raise ValueError(a)
    return text.replace(a,b)
@lru_cache(maxsize=4)
def clock_lib(hidden,vector):
    def read(k):return (ROOT/'src'/k).read_text('utf8')
    raw=read('individuals.c')
    mechanics=read('direct.h')
    if hidden:mechanics=mechanics[:mechanics.index('    const double *u0=')]+read('hidden.h')
    lo=raw.index('static inline void interpolate(');hi=raw.index('API void evaluate_bodies(')
    basis0=read('quantitative.c')
    basis0=change(basis0,'Pair *tmp,Body *child,double *g2){','Pair *tmp,Body *child,double *g2,double *diag,int project,int tick){')
    basis0=change(basis0,'int32_t *meta,double *diag,uint64_t seed){',
        'int32_t *meta,double *diag,double *epoch,int project,uint64_t seed){')
    basis0=change(basis0,'weight,sel,next,G1);','weight,sel,next,G1,epoch,project,i+1);')
    basis0=change(basis0,'val[k]=breeding+sd[k+3]*gauss(rng);',read('epoch_trait.h'))
    basis0=change(basis0,'n=born;',read('epoch_log.h'))
    basis0=change(basis0,'Config c=parse_cfg(dims,pars);','Config c=parse_cfg(dims,pars); memset(epoch,0,25*sizeof(double));epoch[11]=1.e5;epoch[12]=-1.e5;')
    text='\n'.join([read('draws.h'),raw[:lo],mechanics,raw[hi:],basis0])
    path=WORK/('epoch_'+hashlib.sha256(text.encode()).hexdigest()[:12]+'.c')
    WORK.mkdir(exist_ok=True,parents=True)
    if not path.exists():path.write_bytes(text.encode())
    dll=C.CDLL(str(cc(vector,path)))
    dll.quantitative.argtypes=[C.c_void_p]*19+[C.c_int,C.c_uint64];dll.quantitative.restype=C.c_int
    return dll
class Recorder:
    def __init__(self,hidden,vector,project):
        self.log=np.zeros(len(TOTAL),dtype=np.float64)
        self.d=clock_lib(hidden,vector)
        self.project=project
    def quantitative(self,*args):
        return self.d.quantitative(*args[:-1],self.log.ctypes.data,int(self.project),args[-1])
def model(name,project=False,vector=None,record=True):
    a=Factorization(basis(BASELINE,designs()['log']))
    b=a.bounds('local')
    choice={'nominal':a.t,'local_down':.9*b.upper+.1*a.t,'local_up':.9*b.lower+.1*a.t}
    hidden={'stage_down':Hidden(0,.25),'stage_up':Hidden(.25,0)}
    m=direct(a,choice[name],vector) if name in choice else engine(a,hidden[name],vector)
    if record:m.dll=Recorder(name in hidden,m.m.vector,project)
    return m
def calendar():
    rows=readcsv(RAW/'context_density.csv')
    out={r['assumption']:float(r['median_years']) for r in rows if r['model']=='GTR'}
    assert out['mixed_curve']==20.9 and out['reptile_step']==61.3
    return out
@dataclass(frozen=True)
class Epoch:
    name:str='nominal'
    f:float=.735
    profile:str='fixed'
    interval:str='mixed_curve'
    project:bool=False
    n:int=64
    rate:float=.001
    def length(self):return round(500000/calendar()[self.interval])
    def rule(self):return Scheme(new_ratio=self.rate)
    def prep(self):return BASELINE.stock*profiles(self.f,'log')[self.profile]
    def label(self):return dict(law=self.name,f=self.f,profile=self.profile,interval=self.interval,project=int(self.project),n=self.n,rate=self.rate)
def initial(sim,c,r,seed_root=SEED):
    rule=c.rule()
    s=sim.initial(100,make_seed(seed_root,r,0),replace(rule,initial=0.,residual=0.))
    k=BASELINE.stock*profiles(c.f,'log')['fixed'][0]
    assert np.max(abs(s.bodies))<1.e-14
    return Patch(s.bodies,.78*k[:,None]*sim.m.m.src,s.additive,s.sex)
def check():
    rows=[]
    for j,name in enumerate(['nominal','local_down','local_up','stage_down','stage_up']):
        for vector in ([False,True] if has_simd() else [False]):
            c=Epoch(name=name);k=c.prep()
            x=model(name,vector=vector);z=model(name,vector=vector,record=False)
            p=initial(x,c,20,454004)
            profile=np.repeat(k[0,None],180,axis=0)
            t=np.arange(1,181)
            a=x.travel(p,profile,t,100,246314,c.rule())
            b=z.travel(p,profile,t,100,246314,c.rule())
            for u,v in [(a.obs,b.obs),(a.end.R,b.end.R),(a.end.bodies,b.end.bodies),(a.end.additive,b.end.additive)]:
                np.testing.assert_array_equal(u,v)
            y=a.obs[:,OBS]
            logs=x.dll.log
            np.testing.assert_allclose(logs[:6],[180.,*y[:,[0,1,2,3,5]].sum(0)],atol=1.e-10)
            np.testing.assert_allclose(logs[9:13],[y[:,13].sum(),np.sum(y[:,1]**2),y[:,1].min(),y[:,1].max()],atol=1.e-12)
            assert logs[13]==logs[1] and a.work==b.work
            u=model(name,project=True,vector=vector)
            r=replace(c.rule(),residual=0.,new_ratio=0.)
            p=u.initial(100,2045,r,mean=(1.75,1.4,-.5))
            body=p.bodies.copy()
            cp=u.travel(p,profile[:1],[1],100,14444,r)
            assert cp.end.n>0
            score=cp.end.additive.sum((2,3))
            np.testing.assert_allclose(cp.end.bodies,score,atol=2.e-14)
            np.testing.assert_allclose(u.dll.log[14:17],cp.end.n)
            np.testing.assert_array_equal(p.bodies,body)
            rows.append(dict(law=name,vector=int(vector),updates=a.cycles,work=a.work,max_error=float(abs(a.obs-b.obs).max()),projected=cp.end.n))
    print(pd.DataFrame(rows))
    return rows
if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    dump(DEST/'audit.csv',check())
    for item in ('mixed_curve','reptile_step'):print(item,Epoch(interval=item).length(),Epoch(interval=item).length()*TILES)
