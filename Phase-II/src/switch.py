"""Matched interventions on the small-first side of the survival experiment.
All scores use only the state just before food changes. See protocol/09_switch.md.
"""
from individual import *
from finite import getpaths
from design import envelope
from scipy.special import logsumexp
from scipy.stats import rankdata
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,time,sys
R=OUT/'switch'
SEED=8145763
SEEDS_E=[39737039+3037*i for i in range(8)]
ANCHORS=['clone','midparent','assorted','mosaic','overlap']
ARMS=('control','half','duplicate','equal_mass','equal_logs','compress','upper95','lower05','ancestral_x','shuffle_form','reset_prey')
AT=(0,5,10,20,35,50,70,100,160,230)
def variants(s,q,g):
    a=q.bodies;n=len(a)
    logs=a[:,0]
    def mass(x):
        shift=logsumexp(logs)-logsumexp(x)
        b=a.copy();b[:,0]=x+shift
        return Flock(b,q.R)
    def bodies(x):return Flock(x,q.R)
    yield q
    yield bodies(a[g.choice(n,size=(n+1)//2,replace=False)])
    yield bodies(np.repeat(a,2,axis=0))
    yield mass(np.zeros(n))
    yield bodies(np.broadcast_to(a.mean(0),a.shape).copy())
    yield mass(logs*.5)
    lo,hi=np.quantile(logs,[.05,.95])
    yield mass(np.minimum(logs,hi))
    yield mass(np.maximum(logs,lo))
    b=a.copy()
    r=np.argsort(b[:,0])
    y=np.sort(s.bodies[:,0])
    b[r,0]=np.interp((np.arange(n)+.5)/n,(np.arange(len(y))+.5)/len(y),y)
    yield bodies(b)
    b=a.copy()
    b[:,1:]=a[g.permutation(n),1:]
    yield bodies(b)
    yield Flock(a,s.R)
def risk(sim,b,k):
    # Predictors oriented towards a larger loss probability. Counts also
    # appear explicitly in the counterintuitive higher-N orientation.
    c=sim.evaluate(b)
    Q=sim.m.n*sim.m.G
    x,h,z=b.T
    r=np.exp(x)
    meal=c[:,Q:2*Q]@(k[:,None]*sim.m.src).ravel()
    fit=meal/((1.+meal/c[:,2*Q+1])*c[:,2*Q])
    fitness=sim.w.survival+(1.-sim.w.survival)*fit**sim.w.selection
    one=np.ones(len(x))
    p=one.copy()
    for j in range(70):p=-np.expm1(-fitness*p)
    offspring=np.log(fitness)
    return dict(N=len(b),low_biomass=-r.sum(),small_mean=-x.mean(),lack_largest=-x.max(),narrow=-x.std(),lack_large=-np.sum(r>.5),
          width_small=-np.mean(h+x/3),low_bite=-np.mean(c[:,2*Q+2]),low_demand=-np.mean(c[:,2*Q]),fast_turn=np.mean(c[:,2*Q+3]),
          poor_match=-offspring.mean(),best_match=-offspring.max(),few_offspring=-logsumexp(offspring),f10=-logsumexp(10*offspring),
          f20=-logsumexp(20*offspring),f40=-logsumexp(40*offspring),branching=np.log1p(-p).sum())
def one(sim,seq,rule,token,k=100):
    def seed(j):return make_seed(SEED,*token,j)
    z=sim.initial(k,seed(0))
    start=sim.travel(z,seq[0],[],k,seed(1),rule)
    first=sim.travel(start.end,seq[2][:70],[],k,seed(2),rule)
    q=first.end
    a,b=len(start.end.bodies),len(q.bodies)
    record=dict(replicate=token[-1],at_fork=a,at_switch=b,prefix_work=start.work+first.work,
            before_steps=(100 if start.extinct<0 else start.extinct)+(70 if first.extinct<0 else first.extinct))
    if not b:return record,None
    record.update(risk(sim,q.bodies,seq[2][70]))
    record.update(pre_x=start.end.bodies[:,0].mean(),prey=q.R.sum(),large=q.R[-1].sum(),prey_first=q.R[0].sum())
    mass=np.exp(q.bodies[:,0]).sum()
    traj=[]
    for i,(tag,t) in enumerate(zip(ARMS,variants(start.end,q,np.random.default_rng(seed(3))))):
        if tag in ('equal_mass','compress','upper95','lower05','shuffle_form'):
            assert len(t.bodies)==b and abs(np.exp(t.bodies[:,0]).sum()/mass-1)<2.e-12
        y=sim.travel(t,seq[2][70:],AT,k,seed(i+10),rule)
        record['loss_'+tag]=int(y.extinct>=0)
        record['time_'+tag]=y.extinct
        record['work_'+tag]=y.work
        traj.append(y.obs[:,[0,1,2,6]])
    return record,np.stack(traj)
@lru_cache(maxsize=1)
def simulator(w,shape):
    s=Individuals(w,Food(),shape)
    return s,getpaths(s.m,.735,h=160)
def job(item):
    group,w,block,j,rule_index,s0,n,shape=item
    name=ANCHORS[rule_index]
    token=(int(group=='envelope'),block+1,j,rule_index)
    dest=R/group/f'set_{block+1:02d}_{j}_{name}_{s0:05d}'
    check=dest.with_suffix('.json');path=dest.with_suffix('.csv.gz');data=dest.with_suffix('.npz')
    if check.exists() and data.exists() and path.exists():
        meta=get(check)
        if sha(data)==meta['data'] and sha(path)==meta['table']:return
    sim,seq=simulator(w,shape)
    rows=[];maps=[];ids=[]
    now=time.perf_counter()
    for i in range(s0,s0+n):
        rec,y=one(sim,seq,MODELS[name],(*token,i))
        rows.append(dict(group=group,block=block,world=j,rule=name,**rec))
        if y is not None:maps.append(y);ids.append(i)
    frame=pd.DataFrame(rows)
    with data.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,profiles=np.array(maps),replicate=ids)
    data.with_suffix('.tmp').replace(data)
    frame.to_csv(path,index=False,compression={'method':'gzip','mtime':0})
    put(check,dict(token=token,started=s0,n=n,elapsed=time.perf_counter()-now,survive_switch=len(ids),table=sha(path),data=sha(data),done=utc()))
def design():
    for j,name in enumerate(ANCHORS):
        for i in range(0,8192 if j==0 else 4096,256):
            yield ('anchor',BASELINE,-1,0,j,i,256,(49,25,25))
    for b,seed in enumerate(SEEDS_E):
        for j,w in enumerate(envelope(3,seed)):
            yield ('envelope',w,b,j,0,0,128,(33,17,17))
def run():
    tasks=list(design())
    lib(has_simd())
    for k in ('anchor','envelope'):(R/k).mkdir(exist_ok=True,parents=True)
    put(R/'config.json',dict(arms=ARMS,conditional_after=70,times=AT,profile=['N','x','sd','relative_kg'],seeds=SEEDS_E,root=SEED,models=ANCHORS))
    jobs=int(os.environ.get('APEX_JOBS',12))
    now=time.perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        for i,x in enumerate(pool.map(job,tasks)):
            if i%4==0 or i==len(tasks)-1:print(i+1,len(tasks),round(time.perf_counter()-now,2),flush=True)
def auc(x,v):
    n=int(v.sum())
    if n==len(v) or not n:return np.nan
    return (rankdata(x)[v].sum()-n*(n+1)/2)/(n*(len(v)-n))
def grade(d):
    active=d[d.at_switch>0]
    died=active.loss_control.values.astype(bool)
    key=dict(n=len(d),n0=int((d.at_fork>0).sum()),alive=len(active),lost=int(died.sum()))
    result=[]
    for a in ARMS:
        y=active['loss_'+a].to_numpy()
        delta=y-died.astype(float)
        result.append(dict(arm=a,**key,losses=int(y.sum()),risk=np.mean(y),delta=delta.mean(),mc_se=delta.std(ddof=1)/max(1.,len(y)**.5),
            protected=int((delta<0).sum()),lost_extra=int((delta>0).sum())))
    predictions=[]
    for k in ('N','low_biomass','small_mean','lack_largest','narrow','lack_large','width_small','low_bite','low_demand','fast_turn','poor_match','best_match','few_offspring','f10','f20','f40','branching'):
        a=active[k].to_numpy()
        predictions.append(dict(predictor=k,**key,auc=auc(a,died),mean_lost=np.mean(a[died]) if died.any() else np.nan,mean_alive=np.mean(a[~died]) if (~died).any() else np.nan))
    return result,predictions
def analyze():
    frame=[];inter=[];predict=[]
    for group,w,b,j,k,i,n,shape in design():
        name=ANCHORS[k]
        stem=R/group/f'set_{b+1:02d}_{j}_{name}_{i:05d}'
        assert get(stem.with_suffix('.json'))['table']==sha(stem.with_suffix('.csv.gz'))
        frame.append(pd.read_csv(stem.with_suffix('.csv.gz')))
    z=pd.concat(frame,ignore_index=True)
    z['work']=z.filter(regex='^work_').sum(axis=1)+z.prefix_work
    z['updates']=z.before_steps+np.where(z.at_switch>0,z.filter(regex='^time_').replace(-1,230).sum(axis=1),0.)
    for (g,b,j,k),d in z.groupby(['group','block','world','rule']):
        a,p=grade(d)
        keys=dict(group=g,block=b,world=j,rule=k,work=int(d.work.sum()),updates=int(d.updates.sum()))
        inter.extend([{**keys,**u} for u in a])
        predict.extend([{**keys,**u} for u in p])
    c=pd.DataFrame(inter);r=pd.DataFrame(predict)
    c.to_csv(R/'risk.csv',index=False);r.to_csv(R/'ranking.csv',index=False)
    x=c[(c.group=='anchor')&(c.rule=='clone')].set_index('arm')
    N=r[(r.group=='anchor')&(r.rule=='clone')&(r.predictor=='N')].iloc[0]
    common=r[(r.group=='envelope')&(r.predictor=='N')&(r.lost>=5)&(r.alive-r.lost>=5)]
    m=common.auc.median()
    score=dict(E1=bool(N.auc>.65 and x.loc['half','delta']>.01),E2=bool(x.loc['equal_mass','delta']>.10 and x.loc['ancestral_x','delta']<-.10),
       E3=bool(len(common)>=20 and m>.55),auc=N.auc,half=x.loc['half','delta'],equal_mass=x.loc['equal_mass','delta'],reset_x=x.loc['ancestral_x','delta'],
       informative=len(common),median_auc=float(m) if len(common) else None)
    put(R/'decision.json',score)
    print(score)
    print(x[['losses','risk','delta','mc_se']].round(5))
    print(r[(r.group=='anchor')&(r.rule=='clone')][['predictor','auc','mean_lost','mean_alive']].round(4))
if __name__=='__main__':
    if 'pilot' in sys.argv:
        s,t=simulator(BASELINE,(49,25,25))
        x=one(s,t,MODELS['clone'],(999,0,0,0,1))
        print({k:v for k,v in x[0].items() if k.startswith('loss')})
        print(x[1].shape)
    else:
        if 'analyze' not in sys.argv:run()
        analyze()
