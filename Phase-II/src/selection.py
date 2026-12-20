"""Switch experiment with selective and uniform parental sampling by period.
Unconditional contrasts use new independent post-split streams. No restart
of a lost patch. Hypothetical phenotype interventions are kept distinct.
"""
import itertools,sys,time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from scipy.stats import rankdata
import numpy as np,pandas as pd
from tempo import Trial,OBS,LABELS,get_model
from quantitative import *
from design import designs,envelope
R=OUT/'selection'
PILOT=19711236
# Keep the same indexing for all pilot streams. A new arm uses a separate key.
BRANCHES=['selected','uniform']
MANIP=['return','stay','equal','mean_x','residuals','all_means','reset_food','gradual','cut_count']
MEASURE=['N','x','sd','h','z','relative_kg','edge','R','large_stock','a_x','a_h','a_z','sa_x','sa_h','sa_z','female','edge_x']
def preserve_biomass(q,p,target,rng):
    # Approximate the ancestral mean by changing census, then conserve total
    # mass exactly with a common scale factor. Return the starting state if
    # restoring size would require a smaller mean or move outside the domain.
    if p.n<3:return p
    x=p.bodies[:,0]
    change=target[0]-p.additive[:,0].sum(axis=(1,2)).mean()
    num=max(2,round(p.n*np.exp(-change)))
    if num>=p.n:return p
    idx=rng.choice(p.n,num,replace=False)
    use=Patch(p.bodies[idx].copy(),p.R,p.additive[idx].copy(),p.sex[idx].copy())
    shift=np.log(np.exp(x).sum()/np.exp(use.bodies[:,0]).sum())
    use.bodies[:,0]+=shift
    lo,hi=q.m.bounds[0]
    if (use.bodies[:,0]<lo).any() or (use.bodies[:,0]>hi).any():return p
    use.additive[:,0]+=shift/(2*p.additive.shape[2])
    if abs(np.exp(use.bodies[:,0]).sum()/np.exp(x).sum()-1)>1.e-12:raise ArithmeticError
    return use
def center(sim,p,target,indices):
    if not p.n:raise ValueError
    g=p.additive.copy();body=p.bodies.copy()
    shift=target-g.sum(axis=(-1,-2)).mean(axis=0)
    for j in indices:
        l,h=sim.m.bounds[j]
        g[:,j]+=shift[j]/(2*g.shape[2])
        vals=body[:,j]+shift[j]
        body[:,j]=h-abs((vals-l)%(2*(h-l))-(h-l))
    return Patch(body,p.R,g,p.sex)
def census(p,n,rng):
    n=max(n,2)
    if n>=p.n:return p
    i=rng.choice(p.n,n,replace=False)
    return Patch(p.bodies[i],p.R,p.additive[i],p.sex[i])
@lru_cache(maxsize=2)
def recipe(c):
    q=get_model(c.w,c.style,c.shape)
    pre,early,late=schedule(q.m,c.f,length=c.duration,amp=c.amp,pre=c.pre,h=c.h)
    L=c.duration
    hold=np.concatenate([late[:L],late[2*L:]])
    # Linear driver ramp over the first quarter of the second period.
    # It preserves total capacity. Relative food composition changes.
    width=max(1,L//4)
    mix=late[L:].copy()
    alfa=(np.arange(width)+.5)/width
    mix[:width]=(1.-alfa[:,None])*late[0]+alfa[:,None]*late[L]
    return q,pre,late[:L],late[L:],hold,mix
def make_record(t):
    return dict(loss=t.extinct,stop=t.reproductive_loss,steps=t.cycles,work=t.work,minimum=t.minimum)
def snapshots(row,k,t):
    return {k+x:float(row[REPORT.index(x)]) for x in t}
def at_switch(case,root,token):
    seed=lambda i:make_seed(root,*token,i)
    q,pre,phase,*_=recipe(case)
    z=q.initial(case.scale,seed(0),case.rule)
    y=q.travel(z,pre,[case.pre],case.scale,seed(1),case.rule)
    first=[q.travel(y.end,phase,[case.duration],case.scale,seed(2+i),replace(case.rule,uniform=i==1)) for i in range(2)]
    return y,first
def course(case,root,token,wanted):
    seed=lambda i:make_seed(root,*token,i)
    q,pre,phase,back,hold,smooth=recipe(case)
    L=case.duration
    y,first=at_switch(case,root,token)
    pre_info=dict(N_pre=y.end.n,**{'pre_'+j:t for j,t in make_record(y).items()},**snapshots(y.obs[0],'pre_',('a_x','a_h','a_z')))
    target=y.end.additive.sum(axis=(-1,-2)).mean(axis=0) if y.end.n else np.zeros(3)
    forks=[];ends=[]
    for j,(label,a) in enumerate(zip(BRANCHES,first)):
        branch=dict(branch=label,nonempty_mates=0,biomass=0.,max_kg=np.nan,**make_record(a),**snapshots(a.obs[0],'',MEASURE))
        s=a.end
        if s.n:
            branch.update(nonempty_mates=int(a.reproductive_loss<0),biomass=float(np.exp(s.bodies[:,0]).sum()*M0),max_kg=float(M0*np.exp(s.bodies[:,0]).max()))
        forks.append(branch)
        for arm in wanted:
            if (j and arm not in ('return','stay','equal','gradual')):continue
            target_rule=replace(case.rule,uniform=arm=='equal')
            p=s
            if s.n and arm in ('mean_x','residuals','all_means'):
                idx={'mean_x':(0,),'residuals':(1,2),'all_means':(0,1,2)}[arm]
                p=center(q,s,target,idx)
            if s.n and arm=='reset_food':p=Patch(s.bodies,y.end.R,s.additive,s.sex)
            if s.n and arm=='cut_count':p=census(s,y.end.n,np.random.default_rng(seed(5)))
            if s.n and arm=='mass_balance':p=preserve_biomass(q,s,target,np.random.default_rng(seed(6)))
            food={'stay':hold,'gradual':smooth}.get(arm,back)
            fork_seed=seed(40 if arm=='mass_balance' else 11+j*len(MANIP)+MANIP.index(arm))
            times=[0,5,20,60,L,L+case.h]
            assert L>60
            t=q.travel(p,food,times,case.scale,fork_seed,target_rule)
            r=dict(branch=label,arm=arm,**make_record(t))
            for period,frame in zip(('initial','five','twenty','sixty','end','post'),t.obs):
                take=MEASURE if period in ('initial','end','post') else ('N','x','R','large_stock','a_x')
                r.update(snapshots(frame,period+'_',take))
            r['effective_initial']=int(len(p.sex)>0 and p.sex.max()>p.sex.min())
            ends.append(r)
    return pre_info,forks,ends
def outfiles(dest,j,start):
    stem=dest/f'panel_{j:04d}_{start:05d}'
    files=[stem.with_suffix('.'+k+'.csv.gz') for k in ['pre','first','after']]
    return files,stem.with_suffix('.json')
def compute(config):
    dest,root,j,case,begin,n,wanted=config
    files,f=outfiles(dest,j,begin)
    if f.exists() and all(p.exists() for p in files):
        meta=get(f)
        if meta['sha']==[sha(p) for p in files] and meta['n']==n:return
    t=time.perf_counter()
    rows=[];forks=[];arms=[]
    for u in range(begin,begin+n):
        start,a,b=course(case,root,(j,u),wanted)
        rows.append(dict(id=u,**start))
        forks.extend([dict(id=u,**v) for v in a])
        arms.extend([dict(id=u,**v) for v in b])
    for p,z in zip(files,[rows,forks,arms]):
        tmp=p.with_suffix('.tmp')
        pd.DataFrame(z).to_csv(tmp,index=False,compression={'method':'gzip','mtime':0,'compresslevel':4})
        tmp.replace(p)
    put(f,dict(j=j,start=begin,n=n,wanted=wanted,done=utc(),seconds=time.perf_counter()-t,sha=[sha(p) for p in files]))
def run(dest,plan,seed,workers=10):
    t=time.perf_counter()
    addon(has_simd());lib(has_simd())
    dest.mkdir(exist_ok=True,parents=True)
    put(dest/'plan.json',dict(seed=seed,entries=[dict(config=asdict(c),label=label,n=n,size=size,interventions=arms) for label,c,n,size,arms in plan]))
    tasks=[(dest,seed,j,c,i,size,arms) for j,(_,c,n,size,arms) in enumerate(plan) for i in range(0,n,size)]
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',workers))) as pool:
        for j,_ in enumerate(pool.map(compute,tasks)):
            if j%8==0 or j==len(tasks)-1:print(j+1,len(tasks),round(time.perf_counter()-t,2),flush=True)
    put(dest/'clock.json',dict(wall=time.perf_counter()-t,done=utc(),jobs=len(tasks)))
def read(dest,plan,j):
    label,case,n,size,arms=plan[j]
    allrows=[[],[],[]]
    for i in range(0,n,size):
        files,f=outfiles(dest,j,i)
        assert get(f)['sha']==[sha(p) for p in files]
        for u,p in enumerate(files):allrows[u].append(pd.read_csv(p))
    p,a,b=[pd.concat(r,ignore_index=True) for r in allrows]
    assert len(p)==n and len(a)==2*n
    assert (b.loss.lt(0)==b.post_N.gt(0)).all()
    return p,a,b
def paired(d):
    x=d.astype(float)
    return dict(n=len(x),mean=x.mean(),se=x.sem(),positive=int((x>0).sum()),negative=int((x<0).sum()))
def pilot():
    dest=R/'pilot'
    plans=[(str(L),Trial(duration=L),48,8,MANIP) for L in (1120,2240,4480)]
    if 'score' not in sys.argv:run(dest,plans,PILOT,4)
    for j in range(len(plans)):
        p,a,b=read(dest,plans,j)
        print(plans[j][0],a.groupby('branch')[['N','a_x','a_h','a_z','biomass']].mean().round(3))
        print((b.assign(persist=b.loss<0)).groupby(['branch','arm'])[['persist','twenty_N','post_N']].mean().round(3).to_string())
if __name__=='__main__':pilot()