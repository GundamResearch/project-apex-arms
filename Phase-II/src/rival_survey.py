"""BQ10. Matched immediate and evolutionary interventions on the developmental cue."""
from reaction_panel import *
from dataclasses import replace
from community import Simulator
from pathlib import Path
BQ10=BQ6/'survey'
BASE10=2047103154
RULES={'natural':0,'silent':1,'constant':2,'absent':3,'truth':4,'centered':5,'pooled':6,'flipped':7,'noise':8,'foreign':0}
TRIALS=list(RULES)+['world'+str(i) for i in range(8)]+['local'+str(i) for i in range(8)]
RECORD=['focal.'+v for v in ('n','arm','L','kg_body','learn','retain','kill','seen','neural','matched','fitness','shared','held')]
RECORD+=[k+'.n' for k in GUILDS[1:]]
assert set(RECORD)<=set(ALL),set(RECORD)-set(ALL)
@lru_cache(maxsize=4)
def new_kernels(t,c,d,dev,vector):
    code=expression_program(t,c,d)+'\n'+decimal((ROOT/'src/rival_survey.h').read_text())
    keys=KERNELS+['allele_probability','transmission','restore','express_stats','projected_birth','rival_poll','exchange_cue','apply_signal','cue_hist']
    if dev:return dict(zip(keys,gpu(code,keys)))
    lib=cpu(code,vector)
    out={k:getattr(lib,k) for k in keys}
    for f in out.values():f.restype=None
    return out
class Survey(Plastic):
    def __init__(self,device=True,turns=24,cap=64,case='trunk',cells=KEYS,vector=True):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=new_kernels(turns,cap,self.d,device,vector)
        self.geo=shape_files(case,device,False);self.sync()
        self.points=PREVIEW;self.pulse=False
    def tape(self,policy,experiments,prior=None):
        self.policy=policy;self.treatments=experiments;self.archive=prior
        assert self.w%2==0 and self.clock==1 and not self.pulse
        self.cues=self.xp.empty((3,self.z,self.cap),'u4')
        self.hist=self.xp.empty((2,self.z,9),'u4')
        self.comparisons=self.xp.zeros((self.steps,3,self.w,9),'i8')
        self.mismatch=self.xp.zeros((self.steps,self.w),'i8')
        self.future=self.xp.zeros((len(self.points),len(experiments),self.z,2))
        self.response0=self.xp.zeros((len(self.points),len(experiments),self.z,len(FIELDS0)))
        self.outside=self.xp.empty((self.steps,self.z),'u4') if prior is None else self.xp.asarray(prior,'u4')
        assert self.outside.shape==(self.steps,self.z)
        if policy=='foreign':assert prior is not None
        self.swaps={'local':0,'world':0}
    def measure(self,tag):
        if tag=='foreign':return self.cues[1]
        if tag in RULES:return self.cues[0]
        name='local' if tag.startswith('local') else 'world'
        local=int(name=='local');round0=int(tag[len(name):])
        x=self.cues[2];j=self.index
        self.call('exchange_cue',self.w,self.pop,self.seeds,self.cues[0],x,j,round0,local,cooperative=self.d*self.cap)
        self.call('cue_hist',self.z,self.pop,x,self.hist[1])
        # Histogram difference in integer arithmetic, computed even for empty demes.
        v=self.hist.reshape(2,self.w,self.d,9).astype('i8')
        diff=v[0]-v[1]
        if not local:diff=diff.sum(1,keepdims=True)
        self.mismatch[j]+=abs(diff).sum((1,2))
        self.comparisons[j,1+local]+=v[1].sum(1)
        self.swaps[name]+=1
        return x
    def feed(self,log=None):
        j=self.index
        if self.archive is None:self.outside[j]=self.pop[:,:,1].reshape(-1)
        size=self.z*self.cap
        self.call('rival_poll',size,self.pop,self.seeds,self.outside[j],self.cues[0],self.cues[1],j)
        self.call('cue_hist',self.z,self.pop,self.cues[0],self.hist[0])
        self.comparisons[j,0]=self.hist[0].reshape(self.w,self.d,9).sum(1)
        slot=self.points.index(j) if j in self.points else -1
        asks=([t for t in self.treatments if t!=self.policy] if slot>=0 else [])+[self.policy]
        for tag in asks:
            signal=self.measure(tag)
            self.call('apply_signal',size,self.pool,self.pop,signal,self.bio,int(RULES.get(tag,0)))
            Simulator.feed(self,log if tag==self.policy else None)
            self.clear()
            if slot>=0:
                self.call('projected_birth',self.z,self.fert,self.road[j],self.queue)
                i=self.treatments.index(tag)
                self.future[slot,i]=self.queue
                self.call('express_stats',self.z*len(FIELDS0),self.bio,self.response0[slot,i])
        self.call('express_stats',self.z*len(FIELDS0),self.bio,self.pattern[j])
    def survey(self,finish=None):
        nt=len(self.treatments);m=len(self.points)
        p=self.host(self.future).reshape(m,nt,self.w,self.d,2).sum(3).transpose(2,0,1,3)
        f=self.host(self.response0).reshape(m,nt,self.w,self.d,len(FIELDS0)).sum(3).transpose(2,0,1,3)
        stop=self.steps if finish is None else finish
        assert np.isfinite(p).all() and np.isfinite(f).all()
        assert not self.host(self.mismatch[:stop]).any()
        assert abs(p[...,0]-p[...,1]).max()<=.000031
        assert not (f[...,-1].max(2)-f[...,-1].min(2)).any()
        h=self.host(self.comparisons[:stop])
        assert np.array_equal(h[:,0].sum(2),self.host(self.pattern[:stop]).reshape(stop,self.w,self.d,-1)[...,-1].sum(2))
        return p,f,h
def configuration(label,mode='reference'):
    h=next(r for r in define('main') if r['pattern']==label and r['policy']=='rival')
    extra={'reference':{},'free':dict(mindcost=0.),'costly':dict(mindcost=2.),'mean':dict(early=1.),
           'no_rival':dict(rival='absent'),'fixed':dict(herb=False,rival='fixed'),'slow':dict(sd=.07),
           'low':dict(rate=0.),'none':dict(standing=False),'innate':dict(stage='fixedmind'),'social':dict(social=0.),
           'recall':{},'gain':{},'food':dict(food='usual'),'drift':dict(neutral=1.),'reward':{},'inactive':{},'smooth':{},
           'baseline':dict(sd=0.,standing=False),'coupled':{}}
    h|=extra[mode];h['rule']=mode
    return h
def configure_new(s,h,n,offset,base=BASE10):
    group=initial(h,offset,n)
    group=[replace(x,seed=base+h['block']*100000+offset+i) for i,x in enumerate(group)]
    s.allocate(group)
    a=s.host(s.recipe)
    lim=h['ceiling']
    a[:,0,26:]=[[0.,-lim,lim,h['sd']]]*2
    rule=h['rule']
    if rule=='recall':a[:,0,26,3]=0.
    if rule=='gain':a[:,0,27,3]=0.
    if rule=='reward':s.treatment({'fake':1.})
    if rule=='inactive':s.treatment({'learning':0.})
    if rule=='smooth':s.params[:,PARAM.index('account')]=2.
    if rule=='coupled':s.params[:,PARAM.index('linkage')]=1.
    s.recipe=s.xp.asarray(a);s.pop[:,0,0]=h['n_start'];s.start()
    return group
def quick():
    BQ10.mkdir(exist_ok=True)
    k=0;run0=perf_counter();accuracy=[]
    for h in (configuration('mosaic'),configuration('wind','no_rival')):
        base=Plastic()
        n=10;finish=9;age=[0,7]
        configure(base,[h],n,902)
        old=base.run(age,finish,True)
        draws=[]
        for dev in [False,True]:
            s=Survey(dev);s.points=age
            configure_new(s,h,n,902,SALT6)
            s.tape('natural',TRIALS)
            cur=s.run(age,finish,True)
            p,f,g=s.survey(finish)
            dif={a:float(np.max(abs(old[a].astype(float)-cur[a]))) for a in old}
            diff0=abs(s.response()[:finish]-base.response()[:finish]).max()
            diff1=abs(p[:,:,0]-base.births()[:,:2,2]).max()
            assert max(*dif.values(),diff0,diff1)<1.e-8
            if dev:
                other=draws[0]
                for x,y in zip(other,(p,f,g)):np.testing.assert_allclose(x,y,atol=1.e-10,rtol=1.e-11)
            draws.append((p,f,g))
            if h['rule']=='no_rival':
                for a in ('constant','silent','centered','noise'):assert (abs(p[:,:,TRIALS.index(a),0]-p[:,:,0,0])>0.).any()
                for a in ('absent','world0','truth','pooled','foreign','local7'):np.testing.assert_array_equal(p[:,:,TRIALS.index(a)],p[:,:,0])
            accuracy.append(dict(device='CUDA' if dev else 'CPU',rule=h['rule'],dif=dif,anatomy=diff0,projection=diff1,exchanges=s.swaps))
            print(accuracy[-1],flush=True)
    put(BQ10/'pilot.json',dict(wall=perf_counter()-run0,n=n,steps=finish,checks=accuracy,ages=age,original_key=SALT6))
if __name__=='__main__':quick()
