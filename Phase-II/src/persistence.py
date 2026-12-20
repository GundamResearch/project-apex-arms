"""Matched finite replays of complete adult phenotypes. See protocol/08_survival.md."""
from individual import *
from finite import getpaths
from design import designs,envelope,record
import numpy as np,pandas as pd,time,sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
R=OUT/'persistence'
DS=67112019
SEEDS_D=[29283871+713*i for i in range(8)]
ENV=('clone','midparent','assorted','mosaic')
F=.735
STEPS=[0,35,70,85,100,120,140,180,220,300,460,740]
KEEP=[2,6,9,11]
FIELDS=[1,2,3,4,5,6,9,10,11]
def domain(group):
    if group=='anchor':
        return [(-1,0,BASELINE)],2048,('ends','partial','log'),tuple(MODELS), (49,25,25)
    assert group=='envelope'
    return [(i,j,w) for i,s in enumerate(SEEDS_D) for j,w in enumerate(envelope(3,s))],128,('ends','log'),ENV,(33,17,17)
def trial(sim,seq,rule,scale,seed_key):
    def seed(idx):return make_seed(*seed_key,idx)
    start=sim.initial(scale,seed(0))
    prefix=sim.travel(start,seq[0],[100],scale,seed(1),rule)
    schedule=[]
    for j in (1,2):
        q=sim.travel(prefix.end,seq[j],STEPS,scale,seed(j+1),rule)
        schedule.append(q)
    y=np.stack([a.obs for a in schedule])
    lost=np.array([a.extinct for a in schedule])
    updates=np.array([len(u) if t<0 else t for u,t in zip(seq,[prefix.extinct,*lost])])
    work=np.array([prefix.work]+[a.work for a in schedule])
    return prefix.obs[0],y[:,:,0].astype(np.int32),y[:,KEEP][:,:,FIELDS],lost,work,updates,np.array([a.min_N for a in schedule])
def rowsims(spec,spectrum,scheme,n,seq,tag,pool):
    scale=100
    op=MODELS[scheme]
    def step(i):
        return trial(spec,seq,op,scale,(*tag,i))
    results=list(pool.map(step,range(n)))
    return dict(zip(['pre','N','obs','lost','work','cycles','least'],[np.stack(a) for a in zip(*results)]))
def base_name(group,b,w,s,rule):
    return R/group/f'block{b+1:02d}_w{w}_{s}_{rule}.npz'
def simulate(group):
    cases,n,styles,rules,shape=domain(group)
    folder=R/group
    folder.mkdir(exist_ok=True,parents=True)
    put(folder/'plan.json',dict(group=group,seed=DS,times=STEPS,keep=[STEPS[i] for i in KEEP],fields=[COLUMNS[i] for i in FIELDS],rules={k:asdict(MODELS[k]) for k in rules},pairs=n,f=F,shape=shape,styles=styles))
    dump(folder/'worlds.csv',[dict(block=b,world=j,**asdict(w)) for b,j,w in cases])
    jobs=int(os.environ.get('APEX_JOBS',16))
    t0=time.perf_counter()
    with ThreadPoolExecutor(jobs) as pool:
        for b,j,w in cases:
            for s,style in enumerate(styles):
                sim=None
                for k,key in enumerate(rules):
                    dst=base_name(group,b,j,style,key)
                    meta=dst.with_suffix('.json')
                    if meta.exists() and dst.exists() and sha(dst)==get(meta)['sha256']:continue
                    if sim is None:
                        sim=Individuals(w,designs()[style],shape)
                        seq=getpaths(sim.m,F)
                    t=time.perf_counter()
                    tag=(DS,int(group=='envelope'),b+1,j,s,k)
                    ans=rowsims(sim,style,key,n,seq,tag,pool)
                    with dst.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**ans)
                    dst.with_suffix('.tmp').replace(dst)
                    put(meta,dict(block=b,world=j,spectrum=style,rule=key,tag=tag,sha256=sha(dst),
                        pairs=n,cycles=int(ans['cycles'].sum()),agent_updates=int(ans['work'].sum()),scheduled=n*1580,elapsed=time.perf_counter()-t,finished=utc(),threads=jobs))
                    print(group,b,j,style,key,round(time.perf_counter()-t,2),round(time.perf_counter()-t0,1),flush=True)
                del sim
def read(group,b,j,style,key):
    path=base_name(group,b,j,style,key)
    assert sha(path)==get(path.with_suffix('.json'))['sha256']
    with np.load(path) as f:return dict(f)
def average(a):
    v=a[np.isfinite(a)]
    return float(np.mean(v)) if len(v)>0 else np.nan
def se(a):
    v=a[np.isfinite(a)]
    return float(np.std(v,ddof=1)/np.sqrt(len(v))) if len(v)>1 else np.nan
def score(a):
    N=a['N'];E=a['lost'];pre=a['pre']
    survived=pre[:,0]>0
    assert np.all((N[:,0,0]==N[:,1,0])&(N[:,0,0]==pre[:,0]))
    assert np.all((N>0)==((E<0)[:,:,None]|(E[:,:,None]>np.array(STEPS)[None,None,:])))
    s=[]
    for t,timeh in enumerate(STEPS):
        flag=N[:,:,t]>0
        diff=flag[:,0].astype(float)-flag[:,1]
        row=dict(time=timeh,at_risk=len(N),at_fork=int(survived.sum()),early_alive=int(flag[:,0].sum()),late_alive=int(flag[:,1].sum()),
            both_alive=int(flag.all(1).sum()),both_dead=int((~flag.any(1)).sum()),early_only=int((diff==1).sum()),late_only=int((diff==-1).sum()),
            gap=diff.mean(),se=se(diff),conditional=average(diff[survived]),first_N=pre[:,0].mean(),mean_early=N[:,0,t].mean(),mean_late=N[:,1,t].mean(),
            lost_second_early=int(((E[:,0]>70)&(E[:,0]<=140)).sum()),lost_second_late=int(((E[:,1]>70)&(E[:,1]<=140)).sum()))
        if t in KEEP:
            y=a['obs'][:,:,KEEP.index(t)]
            for col,label in enumerate(['x','sd','h','z','small','kg_ratio','edge','R','B']):
                row[label+'_early']=average(y[:,0,col])
                row[label+'_late']=average(y[:,1,col])
                row[label+'_paired']=average(y[:,1,col]-y[:,0,col])
            row['paired_x_se']=se(y[:,1,0]-y[:,0,0])
        s.append(row)
    return s
def stats(z):
    x=z[z.time==300];a=x[x.group=='anchor'];e=x[x.group=='envelope']
    def select(t,p='ends',k='clone'):return t[(t.spectrum==p)&(t.rule==k)]
    c=select(a).iloc[0];m=select(a,k='midparent').iloc[0]
    log=select(a,'log').iloc[0]
    d=select(e)
    return dict(D1=bool(c.gap>.10 and c.at_fork/c.at_risk>=.95),D2=bool(c.gap-log.gap>=.08 and m.gap<c.gap/2),D3=bool(d.gap.mean()>.02),
    anchor=float(c.gap),survival_pre=float(c.at_fork/c.at_risk),anchor_midparent=float(m.gap),anchor_log=float(log.gap),
    envelope=float(d.gap.mean()),envelope_se=float(se(d.groupby('block').gap.mean().to_numpy())),positive=int((d.gap>0).sum()),zero=int((d.gap==0).sum()),negative=int((d.gap<0).sum()))
def analysis(groups=('anchor','envelope')):
    parts=[]
    for group in groups:
        cases,_,styles,rules,_=domain(group)
        rows=[]
        for b,j,w in cases:
            for style in styles:
                for key in rules:
                    a=read(group,b,j,style,key)
                    rows.extend([dict(group=group,block=b,world=j,spectrum=style,rule=key,**row) for row in score(a)])
        d=pd.DataFrame(rows)
        parts.append(d)
        d.to_csv(R/group/'outcomes.csv',index=False)
        if group=='anchor':print(d[(d.time==300)&(d.spectrum=='ends')][['rule','at_fork','early_alive','late_alive','gap','se','lost_second_late','x_paired']].round(4).to_string(index=False))
    if len(parts)==2:
        info=stats(pd.concat(parts,ignore_index=True))
        put(R/'decisions.json',info)
        print(info)
        u=parts[1]
        summary=[]
        for (s,k),t in u[u.time==300].groupby(['spectrum','rule']):
            b=t.groupby('block').gap.mean()
            summary.append(dict(spectrum=s,rule=k,gap=t.gap.mean(),q05=t.gap.quantile(.05),median=t.gap.median(),q95=t.gap.quantile(.95),std=t.gap.std(),
                low=t.gap.min(),high=t.gap.max(),positive=int((t.gap>0).sum()),negative=int((t.gap<0).sum()),zero=int((t.gap==0).sum()),conditional=t.conditional.mean(),
                start_rate=t.at_fork.mean()/128,early=t.early_alive.mean()/128,late=t.late_alive.mean()/128,block_se=se(b.values)))
        dump(R/'envelope_summary.csv',summary)
if __name__=='__main__':
    for task in sys.argv[1:]:
        if task=='score':analysis()
        elif task=='anchorcheck':analysis(('anchor',))
        else:simulate(task)
