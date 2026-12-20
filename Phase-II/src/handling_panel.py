"""BX4. Preserved loads, assays and per-world inheritance terms for every paired condition."""
from handling_trial import *
import json
DIRECT=2048
SENS=384
POLICY=['blocked','enabled']
EXTEND=dict(reference={},no_risk=dict(threat=0.),risk1=dict(threat=1.),risk2=dict(threat=.20),density=dict(threat=-1.),
      naked=dict(rival='absent',herb=False),herb=dict(rival='absent'),fixed=dict(rival='fixed',herb=False),resident=dict(rival='fixed'),
      incapable=dict(other=0.),jaw=dict(alternative=1.),half=dict(alternative=.5),chosen=dict(voluntary=1.),rare=dict(voluntary=1.,prior=-2.),
      familiar=dict(voluntary=1.,prior=2.),small=dict(load_code=2),large=dict(load_code=8),
      wide=dict(shape=0),narrow=dict(shape=3),tall=dict(shape=4),variable=dict(shape=-1,load_code=-3),
      prey=dict(load_code=-2),scaled=dict(load_code=-2,shape=-1,meat_share=.18),lots=dict(load_code=-1),
      smooth=dict(account=2.),hard=dict(mu=.5),rough=dict(mu=1.5),powerful=dict(strength=1.5),weak=dict(strength=.5),
      weight20=dict(weight=20./pb.BASEM),weight50=dict(weight=50./pb.BASEM),weight0=dict(weight=0.),
      slope6=dict(tilt=1),slope10=dict(tilt=2),free=dict(work=0.,risk=0.),high=dict(work=4.,risk=4.),walk=dict(power=3.),
      beginner=dict(step=-50.),modified=dict(step=50.),slow=dict(sd=2.),fast=dict(sd=10.),fixedvalue=dict(sd=0.),
      no_price=dict(development=0.),tight=dict(development=.03),rigid=dict(rigid=True),symmetry=dict(end=110),
      alone=dict(social=0.),unpredictable=dict(regime='wind'),unbiased=dict(early=2.),neutral=dict(drift=1.),
      light=dict(mass=.5),heavy=dict(mass=1.5),favourable=dict(food='usual'),starved=dict(rich=.82),
      founder_test=dict(mass=.7,shape=0,load_code=-1),voluntary_wide=dict(shape=0,voluntary=1.,load_code=-1),
      shared=dict(threat=-1.,load_code=-2,voluntary=1.,shape=-1),mixed=dict(shape=-1,load_code=-1),
      forced=dict(step=50.,mass=.6,voluntary=1.,shape=0))
def setting(g):
    if g=='primary':
        for j,r in enumerate([1.,1.5,1.75]):
            for stage,name in product(['allocation','arm','full'],['fixed60','mix40_90']):
                yield recipe(r,stage,name,block=1+j,load_code=4 if name=='fixed60' else -1)
    elif g=='sensitivity':
        for j,r in enumerate([1.,1.5,1.75]):
            for k,v in EXTEND.items():yield recipe(r,'full',k,block=6+j,**v)
    else:raise KeyError(g)
def design(g):
    n=DIRECT if g=='primary' else SENS
    return dict(group=g,n=n,width=512 if g=='primary' else 384,cells=list(setting(g)),policies=POLICY,history=HISTORY,
        cuts=CUTS.tolist(),channels=TXNAMES,ledger=FIELDS_H,regions=list(KEYS),columns=ALL,genes=GP,snapshot=TAKE,
        events=Endpoints.names,seed=SEED,raw=sha(BX/'reference.csv'),loads=pb.LOADS,shape=pb.SCALES,normals=pb.NORMALS,
        first_code=264,source={k:sha(ROOT/'src'/k) for k in ['burden.h','handling.py','handling_trial.py']})
def checkpoint(g,j,k,offset):
    return BURDEN/g/f'm{j:03d}_{k}_{offset:04d}.npz'
def run(g):
    folder=BURDEN/g;folder.mkdir(exist_ok=True,parents=True)
    p=design(g);f=folder/'plan.json'
    if f.exists():assert get(f)==json.loads(json.dumps(p))
    else:put(f,p)
    sig=sha(f);n=p['n'];width=p['width'];t=perf_counter()
    s=None;task=None;fresh=0;total=2*n*len(p['cells']);done=0
    with Meter(.75) as log,ThreadPoolExecutor(1) as pool:
        for offset in range(0,n,width):
            for j,h in enumerate(p['cells']):
                for k in POLICY:
                    fn=checkpoint(g,j,k,offset);m=fn.with_suffix('.json')
                    done+=width
                    if fn.exists() and m.exists():
                        u=get(m);assert sha(fn)==u['sha'] and u['design']==sig and u['cell']==j and u['policy']==k
                        continue
                    if s is None:s=Handler()
                    log.active=fn.stem
                    v,c=cohort(s,h,width,offset,k)
                    c.update(cell=j,design=sig)
                    if task:task.result()
                    task=pool.submit(checkpointer,fn,c,v)
                    if fresh==0 or done%(width*4)==0 or done==total:
                        print(g,done,total,j,h['name'],k,round(c['seconds'],2),round(perf_counter()-t,2),flush=True)
                        if log.records:dump(folder/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
                    fresh+=1
        if task:task.result()
        if log.records:dump(folder/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(folder/('meter_'+log.stamp.replace(':','-')+'.json'),dict(seconds=perf_counter()-t,fresh=fresh,stats=log.stats(),model=model()))
if __name__=='__main__':run('primary');run('sensitivity')
