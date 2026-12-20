"""BG. Operating points, gene tables, scenario configuration and run constants."""
from io_apex import *
import anatomy as an
from habitat import CELLS,KEYS,COLUMNS,scene,routes,armarea
from witness_audit import ASSEMBLY,args as object_args
from moments import cpu,gpu,ptr,ct,source,real,WORK,has_simd,model,Meter,cp,sync
from functools import lru_cache
from time import perf_counter
import pandas as pd,numpy as np
ECO=OUT/'ecosystem'
GUILDS=['focal','rival','grazer','browser']
NG=26;HQ=5
GEN=an.LOC+[an.info('carrion',0.,1.,.033,'fractional effort sought on carrion pool','H',.12)]
HGEN=[an.info('size',-1.55,2.5,.056,'log prey mass versus one tonne'),
    an.info('armor',.01,.99,.031,'defensive allocation','H',.24),
    an.info('vigil',.01,.99,.031,'vigilance','H',.45),
    an.info('escape',.01,.99,.031,'escape capacity','H',.56),
    an.info('diet',.01,.99,.035,'relative browse use','H',.24)]
AG=[v.gene for v in GEN];HG=[v.gene for v in HGEN]
G0=np.array([v.initial for v in GEN]);H0=np.array([v.initial for v in HGEN])
R0=G0.copy();R0[[0,1,2,21,23,25]]=[-.97,-.105,.055,-.42,.27,.38]
H0[0]=np.log(.85)
H1=np.array([np.log(4.5),.46,.36,.38,.75])
STAGES=dict(root=[],base=[0,1,2],arms=[0,1,2,3,4,5,6],body=list(range(19)),
    behaviour=[0,1,2]+list(range(17,26)),all=list(range(26)),fixedarm=[0,1,2]+list(range(7,26)),
    fixedmind=list(range(19))+list(range(21,26)),arms_only=[3,4,5,6],learn_only=[19,20],all25=list(range(25)))
def genes(stage='all',prey=True,rival=True,founder=None):
    def grid(genes,start,indices):
        v=np.zeros((NG,4))
        for i,k in enumerate(genes):v[i]=[start[i],k.lo,k.hi,k.sd if i in indices else 0.]
        return v
    if founder is None:founder=G0
    assert len(founder)==NG
    return np.stack([grid(GEN,founder,STAGES[stage]),grid(GEN,R0,STAGES['all'] if rival else []),
       grid(HGEN,H0,range(HQ) if prey else []),grid(HGEN,H1,range(HQ) if prey else [])])
# All scale settings below are exploratory unless explicitly anchored by a source.
DEFAULT=dict(fmr=.5,contact=1.,learning=1.,mindcost=1.,neuro=1.,social=1.,predictable=.90,flip=0.,fake=0.,
       contrast=1.,days=2.4,meal=.17,hazard=1.,armcost=1.,armrisk=1.,stiffness=1.,action=1.,neuraldelay=1.,
       sight=1.,effort=1.,insulation=1.,surface=.80,thermo=1.,support=1.,shell=1.,tooth=1.,
       preyV=1.,oppose=1.,smooth=0.,gap=1.85,crouch=.16,mouth=1.,guard=1.,pressure=1.,
       scav=1.,excess=1.,mut=1.,spread=1.,neutral=0.,linkage=0.,disp=.04,rain=1.,foliage=1.,capacity=1.,
       herd=20.,assort=0.,selection=1.,fecund=1.,resource=1.,dose=1.,kill=1.,early=0.,niche=1.,
       contactcost=1.,bridge=1.,thermal_size=1.,locomote=1.,immature=1.,gait=1.,crowd=1.,account=0.,intake_exp=.75,bid_exp=.75,sink=1.,bid=50.,handling_time=0.,maturation=0.)
PARAM=list(DEFAULT)
def pars(**kwargs):
    extra=set(kwargs)-set(PARAM)
    if extra:raise ValueError(extra)
    p=DEFAULT|kwargs
    return np.array([p[k] for k in PARAM])
def headers(trials=24,capacity=64,regions=8,extra=''):
    assert 4<=trials<=96 and capacity%32==0 and 1<=regions<=8
    names=dict(NG=NG,HQ=HQ,NE=len(COLUMNS),NP=len(PARAM),TURNS=trials,CAP=capacity,DEM=regions)
    hdr=''.join('#define '+n+' '+str(v)+'\n' for n,v in names.items())
    hdr+=''.join('#define C_'+k.upper()+' '+str(i)+'\n' for i,k in enumerate(PARAM))
    hdr+=''.join('#define AREA_'+str(i)+' '+real(x)+'\n' for i,x in enumerate(armarea()))
    return hdr+extra
def program(more=(),single=False,trials=24,capacity=64,regions=8,extra=''):
    return source(ASSEMBLY+('randomeco.h','animal.h','behaviour.h')+more,single,headers(trials,capacity,regions,extra))
def inputs(scenario='historic',mode='native',migration=.04,clock=1,cells=KEYS):
    indices=[KEYS.index(c) for c in cells]
    return scene(scenario,mode if mode in ('shelf','flood') else 'native')[:,indices],routes(mode,migration,clock,scenario,indices)
def save():
    ECO.mkdir(exist_ok=True,parents=True)
    dump(ECO/'genes.csv',[dict(guild=GUILDS[j],index=i,key=v.gene,description=v.meaning,initial=genes()[j,i,0],lower=v.lo,upper=v.hi,sd=v.sd)
          for j in range(4) for i,v in enumerate(GEN if j<2 else HGEN)])
    dump(ECO/'default.csv',[dict(key=k,setting=v) for k,v in DEFAULT.items()])
if __name__=='__main__':save()