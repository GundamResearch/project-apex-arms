"""BH. World simulator, common sources for FP64 CPU, FP64 CUDA and FP32 CUDA."""
from assay import *
from dataclasses import dataclass,replace
import json
BH=ECO/'worlds'
OBS=['pursue' if k=='persist' else k for k in STATS]+['extra_cost','neural','kg_body','seek_carrion','fresh','shared']
FORAGE=['kg_body','survival','hits','removed','open_bid','wood_bid','need','plants','birth']
DYNAMIC=['n','arrival','effective']
PL= DYNAMIC+AG+['sq_'+k for k in AG]+OBS+['L','A','J','G','coverage','strong_arm','short_arm']
HL= DYNAMIC+HG+['sq_'+k for k in HG]+FORAGE
ENV=['grass','woods','used_grass','used_woods','removed','edible','fresh','sought','scav','lost','small','large','wood','npp','land','temperature']
ALL=[n+'.'+v for n,d in zip(GUILDS+['food'],[PL,PL,HL,HL,ENV]) for v in d]
NDATA=len(ALL);QCOLS=['F','R','S','B','intake','injury','kills','duplicates','food_error','plant_error','tally_error','overspent','edible','residual']
assert len(PL)==100 and len(HL)==22 and NDATA==260
assert len(set(ALL))==len(ALL)
FIELDS={k:j for j,k in enumerate(ALL)}
KERNELS=['start_life','encounter','account','prefix_life','recruit','snapshot','inspect']
@dataclass(frozen=True)
class World:
    seed:int=310475
    stage:str='all'
    force:str='historic'
    mode:str='native'
    prey:bool=True
    competitor:str='evolving' # absent, fixed, evolving
    start:str='plains'
    controls:tuple=()
    founder:tuple=()
    variant:str='default'
def spec(**kwargs):
    extra=kwargs.pop('controls',{})
    return World(controls=tuple(sorted(extra.items())),**kwargs)
@lru_cache(maxsize=12)
def assembly(turns,cap,d,device,single,vector):
    code=program(('assay.h','arena.h','ledger.h','snapshot.h'),single,turns,cap,d)
    if device:return dict(zip(KERNELS,gpu(code,KERNELS)))
    c=cpu(code,vector)
    lib={k:getattr(c,k) for k in KERNELS}
    for f in lib.values():f.restype=None
    return lib
@lru_cache(maxsize=1)
def shape_files(case,device,single):
    a=object_args(case,np.float32 if single else np.float64)
    return [cp.asarray(v) for v in a] if device else a
@lru_cache(maxsize=96)
def maps(scenario,mode,dispersal,clock,cells):
    return inputs(scenario,mode,dispersal,clock,cells)
def prepare(w,cap,clock,cells):
    ctrl=dict(w.controls)
    # 'disp' is the nominal emigration fraction per forcing interval.
    a,b=maps(w.force,w.mode,ctrl.get('disp',DEFAULT['disp']),clock,tuple(cells))
    u=genes(w.stage,w.prey,w.competitor=='evolving',w.founder if w.founder else None)
    n=np.zeros((len(cells),4),'u4')
    assert w.start in ['plains','west','north','wide','empty']
    for j,c in enumerate(cells):
        home=w.start=='wide' or (w.start=='plains' and j==0) or (w.start=='north' and c in KEYS[:6]) or (w.start=='west' and c in ('Plains','South','Alberta'))
        n[j]=[round(.62*cap) if home else 0,round(.47*cap) if w.competitor!='absent' else 0,round(1.40*cap),round(1.32*cap)]
    return keys(w.seed),pars(**ctrl),u,n,a,b
class Simulator:
    def __init__(self,turns=24,cap=64,case='trunk',cells=KEYS,device=True,single=False,vector=True):
        if cap not in (32,64,128,256) or len(cells)>8:raise ValueError('capacity or regions')
        self.cells=tuple(cells)
        self.turns,self.cap,self.case,self.device,self.single=turns,cap,case,device,single
        self.xp=cp if device else np
        self.dt=np.float32 if single else np.float64
        self.d=len(self.cells)
        self.kernels=assembly(turns,cap,self.d,device,single,vector)
        self.geo=shape_files(case,device,single)
        self.sync()
    def sync(self):
        if self.device:sync()
    def host(self,x):
        if self.device:return x.get()
        return x.copy()
    def call(self,key,size,*data,cooperative=0,logical=None):
        n=size if logical is None else logical
        k=self.kernels[key]
        if self.device:
            args=[np.int32(x) if isinstance(x,int) else x for x in data]
            nblock=((size+127)//128) if not cooperative else size
            k((nblock,),(cooperative or 128,),(*args,np.int32(n)))
        else:
            args=[ct.c_int(x) if isinstance(x,int) else ptr(x) for x in data]
            k(*args,ct.c_int(n))
    def allocate(self,worlds,clock=1):
        xp=self.xp;dt=self.dt
        self.w=len(worlds);self.z=z=self.w*self.d
        self.clock=clock
        self.steps=264*clock;self.index=0
        if len(set(a.seed for a in worlds))<len(worlds):pass # matched streams allowed
        all_data=zip(*[prepare(a,self.cap,clock,self.cells) for a in worlds])
        k,p,r,n,e,m=[np.stack(g) for g in all_data]
        self.seeds=xp.asarray(k,'u4')
        self.params=xp.asarray(p,dt);self.recipe=xp.asarray(r,dt)
        self.pop=xp.asarray(n,'u4');self.babies=xp.empty_like(self.pop)
        self.arrived=xp.zeros_like(self.pop);self.moves=xp.zeros_like(self.pop)
        self.env=xp.asarray(np.ascontiguousarray(e.swapaxes(0,1),dtype=dt))
        self.road=xp.asarray(np.ascontiguousarray(m.swapaxes(0,1),dtype=dt))
        c=self.cap
        self.pool=xp.empty((z,6*c,NG),dt)
        self.grown=xp.empty_like(self.pool)
        self.hits=xp.zeros((z,4*c),'u4')
        self.victim=xp.empty((z,self.turns,c*2),'i4')
        self.claim=xp.empty((z,self.turns,c*2),dt)
        self.report=xp.zeros((z,c*2,len(OBS)),dt)
        self.forage=xp.zeros((z,c*4,len(FORAGE)),dt)
        self.bill=xp.zeros((z,len(ENV)),dt)
        self.weight=xp.zeros((z,6*c),'u4')
        self.cdf=xp.zeros_like(self.weight)
        self.fert=xp.zeros((z,4),'u4')
        self.call('start_life',z*6*c,self.recipe,self.pop,self.seeds,self.params,self.pool)
        return self
    def feed(self,log=None):
        z,c,gen=self.z,self.cap,self.index
        e=self.env[gen//self.clock]
        self.hits.fill(0)
        self.call('encounter',z*2*c,self.pool,self.pop,self.seeds,e,self.params,*self.geo,
           self.hits,self.victim,self.claim,self.report,gen,logical=z)
        self.call('account',z,self.pool,self.pop,e,self.params,self.hits,self.victim,self.claim,
           self.report,self.forage,self.weight,self.bill,cooperative=c*2)
        self.call('prefix_life',4*z,self.weight,self.pop,self.cdf,self.fert)
        if log is not None:
            self.call('inspect',z,self.pop,self.report,self.forage,self.bill,self.hits,self.weight,
                self.fert,log,cooperative=c*2)
    def evolve(self):
        z,c,gen=self.z,self.cap,self.index
        self.call('recruit',4*z,self.pool,self.pop,self.params,self.seeds,self.recipe,
                 self.road[gen//self.clock],self.cdf,self.fert,self.grown,self.babies,self.moves,gen,cooperative=2*c)
        self.pool,self.grown=self.grown,self.pool
        self.pop,self.babies=self.babies,self.pop
        self.arrived,self.moves=self.moves,self.arrived
        self.index+=1
    def observe(self,save):
        self.call('snapshot',self.z*NDATA,self.pool,self.pop,self.report,self.forage,self.bill,
           self.weight,self.fert,self.arrived,save)
    def run(self,times=None,finish=None,keep=False,visit=None):
        start=self.index
        xp=self.xp
        if finish is None:finish=self.steps
        if times is None:times=np.unique(np.rint(np.linspace(start,finish-1,13)).astype(int))
        times=np.asarray(times,dtype=int)
        assert np.all((times>=self.index)&(times<finish)) and finish<=self.steps
        card=xp.empty((len(times),self.w,self.d,NDATA),self.dt)
        checks=xp.empty((finish-start,self.w,self.d,len(QCOLS)),self.dt)
        at={int(w):j for j,w in enumerate(times)}
        while self.index<finish:
            self.feed(checks[self.index-start])
            if self.index in at:self.observe(card[at[self.index]])
            if visit is not None:visit(self)
            self.evolve()
        h=self.host(checks)
        y=self.host(card)
        end=self.host(self.pop)
        # Inactive species cannot return after global absorption.
        counts=np.concatenate([h[...,:4],end[None,...]])
        assert np.isfinite(y).all() and np.isfinite(h).all() and np.min(counts)>=0
        assert np.max(counts/[self.cap,self.cap,2*self.cap,2*self.cap])<=1.
        assert (np.diff((np.sum(counts,axis=2)>0).astype('i1'),axis=0)<=0).all()
        err=np.max(h[...,7:12],axis=(0,1,2))
        if np.max(err)> (.0001 if self.single else 1.e-9):raise FloatingPointError(err)
        out=dict(time=times,snapshot=y,qc=h,terminal=end)
        if keep:out['genes']=self.host(self.pool).reshape(self.w,self.d,6*self.cap,NG)
        return out
def quick():
    BH.mkdir(parents=True,exist_ok=True)
    w=[spec(seed=1,start='wide'),spec(seed=13,competitor='absent',prey=False),spec(seed=42),spec(seed=11,start='empty')]
    for single in (False,True):
        t=[]
        for gpu in (False,True):
            a=perf_counter()
            sim=Simulator(single=single,device=gpu)
            sim.allocate(w)
            before=perf_counter();x=sim.run(times=[0,1,3,7],finish=8,keep=True)
            print('pilot',gpu,single,round(before-a,3),round(perf_counter()-before,3),x['terminal'].sum(1).tolist(),x['qc'][...,7:12].max(),flush=True)
            t.append(x)
        print('diff',{k:np.max(abs(t[0][k]-t[1][k])) for k in ('genes','qc','snapshot')},flush=True)
if __name__=='__main__':quick()