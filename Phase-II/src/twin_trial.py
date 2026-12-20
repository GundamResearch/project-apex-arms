"""Locked replicate test for identical aperiodic autocorrelations."""
from twins import *
from scipy.stats import binomtest
SEED=44781337
N=2048
SIZE=128
def jobs():
    return [item for item in development() if item['duration']==43]
def dest(i,s):return R/'hold'/f'case_{i:03d}_{s:04d}.npz'
def worker(arg):
    i,s=arg
    path=dest(i,s)
    check=path.with_suffix('.json')
    if path.exists() and check.exists() and get(check)['sha256']==sha(path):return
    t=time.perf_counter()
    item=jobs()[i]
    x,k=one(item,SEED,(i,s),SIZE)
    with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,data=x)
    path.with_suffix('.tmp').replace(path)
    put(check,dict(prefix=k,elapsed=time.perf_counter()-t,done=utc(),sha256=sha(path)))
def run():
    t=time.perf_counter()
    if not (R/'schedules.csv').exists():
        R.mkdir(exist_ok=True,parents=True)
        dump(R/'schedules.csv',make_cases())
    assert pairs()==make_cases()
    lib(has_simd())
    (R/'hold').mkdir(exist_ok=True)
    cfg=jobs()
    assert len(cfg)==96
    put(R/'hold.json',dict(seed=SEED,columns=KEYS,N=N,size=SIZE,entries=len(cfg)))
    # Round robin across families.
    plan=[(i+offset,s) for s in range(0,N,SIZE) for i in range(48) for offset in (0,48)]
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',10))) as pool:
        for j,y in enumerate(pool.map(worker,plan)):
            if j%24==0 or j+1==len(plan):print(j+1,len(plan),round(time.perf_counter()-t,2),flush=True)
    put(R/'clock.json',dict(elapsed=time.perf_counter()-t,done=utc()))
def trial(i):
    a=[]
    for s in range(0,N,SIZE):
        path=dest(i,s)
        assert get(path.with_suffix('.json'))['sha256']==sha(path)
        with np.load(path) as z:a.append(z['data'])
    return np.concatenate(a)
def family(d,token):
    rng=np.random.default_rng(make_seed(SEED,161,token))
    squares=d.mse_unbiased.mean()
    j=d.discord.to_numpy()
    null=2*rng.binomial(j,.5,(99999,len(j)))-j
    value=((d.a-d.b)**2).sum()
    p=(1+np.sum(np.sum(null**2,axis=1)>=value))/100000
    return dict(n=len(d),mse=squares,rms_display=np.sqrt(max(squares,0)),raw=np.sqrt((d.survival**2).mean()),null_p=p,max_abs=d.survival.abs().max(),adjusted_hits=int((d.holm<.05).sum()))
def score():
    results=[]
    for i,cfg in enumerate(jobs()):
        x=trial(i)
        u=evaluate(x)
        p=u['a']-u['both'];q=u['b']-u['both']
        g=p+q
        v=dict((k,z) for k,z in cfg.items() if k!='world')
        pair=pairs()[cfg['id']]
        results.append(dict(trial=i,family=pair['family'],local_match=pair['local'],**v,**u,discord=g,
            mse_unbiased=((p-q)**2-g)/(N*(N-1)),p=binomtest(p,g).pvalue if g else 1.))
    d=pd.DataFrame(results)
    t=d.p.sort_values()
    d['holm']=(t*np.arange(len(t),0,-1)).cummax().clip(upper=1.)
    d.to_csv(R/'held.csv',index=False)
    r=pd.DataFrame([dict(family=k,**family(z,i)) for i,(k,z) in enumerate(d.groupby('family'))])
    panels=[]
    for j,((k,m,f),z) in enumerate(d.groupby(['family','method','f'])):
        panels.append(dict(family=k,method=m,f=f,**family(z,j+2)))
    pd.DataFrame(panels).to_csv(R/'panels.csv',index=False);r.to_csv(R/'families.csv',index=False)
    g=r.set_index('family')
    target=d.query("id==3 and f==.8 and method=='clone'").iloc[0]
    keep=d.query("family=='short' and holm<.05")
    results=dict(H1=bool((keep.survival.abs()>.05).any() and g.loc['short','null_p']<.025),
        H2=bool(g.loc['blocks','mse']>.03**2 and g.loc['blocks','null_p']<.025),
        H3=bool(target.survival>.10),pilot_winner=target.survival)
    put(R/'decisions.json',results)
    print(r.to_string(index=False))
    print(d.loc[d.survival.abs().nlargest(8).index,['id','method','f','a','b','survival','se','holm']].to_string(index=False))
    print(results)
if __name__=='__main__':
    if 'score' not in sys.argv:run()
    score()