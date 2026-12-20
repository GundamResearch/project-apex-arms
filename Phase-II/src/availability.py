"""Testable prey-support scenarios. Sizes from Wosik & Evans are opportunities.
Study the time of an intermediate resource at fixed external moments.
"""
from sizes import *
import sys,time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import pandas as pd
R=OUT/'availability'
PILOT=8834187
@dataclass(frozen=True)
class Setting:
    spectrum:Support
    label:str
    duration:int=4480
    f:float=.735
    active:float=.10
    background:float=.001
    reset:bool=False
    origin:str='timing'
    w:World=BASELINE
    shape:tuple=(33,17,17)
    rule:Scheme=Scheme()
    scale:int=100
    exposure:float=1.
    def __post_init__(self):
        assert self.duration>60
        assert self.origin in ('timing','fossil')
    @property
    def timing(self):return self.origin=='timing'
@lru_cache(maxsize=2)
def make_sim(screen,base,shape,world):
    sim=SizeIndividuals(world,screen,shape,alpha0=base)
    return Quantitative(sim)
@lru_cache(maxsize=1)
def recipe(c):
    bg=c.background if c.timing else None
    q=make_sim(c.spectrum,bg,c.shape,c.w)
    w=q.m.w
    def block(size,level,act):
        a=c.active if act else bg
        x=q.m.m.K(logit(c.f)-logit(w.heavy)+level,alpha=a)
        return np.tile(x,(size,1))
    pre=block(100,0.,False);post=block(160,0.,False)
    first=[];second=[]
    for j in range(2):
        if c.timing:
            first.append(block(c.duration,-c.exposure,bool(j)))
            second.append(block(c.duration,c.exposure,bool(j)))
        else:
            first.append(block(c.duration,c.exposure if not j else -c.exposure,False))
            second.append(block(c.duration,-c.exposure if not j else c.exposure,False))
    if c.timing:
        np.testing.assert_allclose(first[0][0]+second[1][0],first[1][0]+second[0][0],rtol=1.e-13,atol=1.e-13)
    else:
        np.testing.assert_array_equal(first[0],second[1])
        np.testing.assert_array_equal(first[1],second[0])
    return q,pre,first,second,post
def adjust(p,supply,active):
    if not active or not p.n:return p
    # Repartition the existing prey stock without changing its total or
    # pooled defence frequencies. This removes the cost of slow build-up.
    y=(supply/supply.sum())[:,None]*p.R.sum(axis=0)[None,:]
    assert abs(y.sum()-p.R.sum())<1.e-10
    return Patch(p.bodies,y,p.additive,p.sex)
def take(j,keys):
    return [j[REPORT.index(k)] for k in keys]
HEAD=('N','x','sd','h','z','edge','a_x','a_h','a_z','R','large_stock')
TAIL=('N','x','relative_kg','a_x','a_h','a_z','edge','R')
def columns(c):
    fields=['updates','work','prep_loss','N0']
    for label in (('thin','full') if c.timing else ('early','late')):
        fields+=[label+'_'+k for k in ('loss',*HEAD,'mid_stock')]
    for label in (('neither','after','before','both') if c.timing else ('early','late')):
        fields+=[label+'_'+k for k in ('later_loss','lost_mates','minimum','N_20','N_60',*('join_'+x for x in TAIL),*('post_'+x for x in TAIL))]
    assert len(set(fields))==len(fields)
    return fields
def one(c,token,seed_root):
    seed=lambda k:make_seed(seed_root,*token,k)
    q,pre,first,second,post=recipe(c)
    scale=c.scale;rule=c.rule
    z=q.initial(scale,seed(0),rule)
    p=q.travel(z,pre,[100],scale,seed(1),rule)
    steps=p.cycles;work=p.work
    L=c.duration
    out=[p.extinct,p.end.n];prefix=[]
    for j in range(2):
        y=q.travel(adjust(p.end,first[j][0],c.reset),first[j],[L],scale,seed(2+j),rule)
        steps+=y.cycles;work+=y.work
        out.extend([y.extinct,*take(y.obs[0],HEAD),y.end.R[1:-1].sum() if y.end.n else np.nan])
        prefix.append(y.end)
    for j in range(2):
        for k in (range(2) if c.timing else [j]):
            y=q.travel(adjust(prefix[j],second[k][0],c.reset),second[k],[20,60,L],scale,seed(4+j*2+k),rule)
            t=q.travel(adjust(y.end,post[0],c.reset),post,[160],scale,seed(8+j*2+k),rule)
            steps+=y.cycles+t.cycles;work+=y.work+t.work
            loss=y.extinct if y.extinct>=0 else (L+t.extinct if t.extinct>=0 else -1)
            lose=y.reproductive_loss if y.reproductive_loss>=0 else (L+t.reproductive_loss if t.reproductive_loss>=0 else -1)
            out.extend([loss,lose,min(t.minimum,y.minimum),y.obs[0,0],y.obs[1,0],*take(y.obs[-1],TAIL),*take(t.obs[-1],TAIL)])
    return np.array([steps,work,*out])
def dest(path,j,b):return path/f'set_{j:04d}_{b:05d}.npz'
def task(spec):
    path,j,b,case,num,seed=spec
    file=dest(path,j,b)
    meta=file.with_suffix('.json')
    if file.exists() and meta.exists():
        info=get(meta)
        if info['sha256']==sha(file) and info['seed']==seed and info['n']==num:return
    t=time.perf_counter()
    data=np.stack([one(case,(j,r),seed) for r in range(b,b+num)])
    assert data.shape==(num,len(columns(case)))
    with file.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,data=data)
    file.with_suffix('.tmp').replace(file)
    put(meta,dict(n=num,seed=seed,b=b,j=j,sha256=sha(file),done=utc(),elapsed=time.perf_counter()-t))
def launch(path,plan,seed,jobs=10):
    addon(has_simd());lib(has_simd())
    path.mkdir(exist_ok=True,parents=True)
    t=time.perf_counter()
    put(path/'plan.json',dict(seed=seed,cases=[dict(id=j,n=n,chunk=ch,**asdict(c)) for j,(c,n,ch) in enumerate(plan)],
        columns_timing=columns(Setting(single(),'example')),columns_fossil=columns(Setting(fossil(),'example',origin='fossil'))))
    todo=[(path,j,b,c,ch,seed) for j,(c,n,ch) in enumerate(plan) for b in range(0,n,ch)]
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',jobs))) as pool:
        for j,y in enumerate(pool.map(task,todo)):
            if j%6==0 or j+1==len(todo):print(j+1,len(todo),round(time.perf_counter()-t,2),flush=True)
    put(path/'clock.json',dict(jobs=len(todo),elapsed=time.perf_counter()-t,done=utc()))
def load_case(path,j,c,n,ch):
    arr=[]
    for b in range(0,n,ch):
        f=dest(path,j,b)
        assert get(f.with_suffix('.json'))['sha256']==sha(f)
        with np.load(f) as u:arr.append(u['data'])
    z=pd.DataFrame(np.concatenate(arr),columns=columns(c))
    assert len(z)==n
    return z
def score(path,plan):
    series=[];totals=[]
    for j,(c,n,ch) in enumerate(plan):
        z=load_case(path,j,c,n,ch)
        m=c.spectrum
        details=dict(case=j,label=c.label,origin=c.origin,L=c.duration,f=c.f,n=n,lo=m.kg[0],hi=m.kg[-1],moment=m.moment,
            theta=m.loc[1] if c.timing else np.nan,mid_kg=m.kg[1] if c.timing else np.nan,active=c.active if c.timing else np.nan,
            base=c.background if c.timing else np.nan,reset=c.reset,exposure=c.exposure,k=c.scale,bins=len(m.kg),blend=m.mix)
        r=dict(**details,pre=int((z.N0>0).sum()),updates=z.updates.sum(),work=z.work.sum())
        labels=('neither','after','before','both') if c.timing else ('early','late')
        for p in labels:
            x=z[p+'_post_N']>0
            assert np.array_equal(x,z[p+'_later_loss']<0)
            r[p]=int(x.sum())
            r[p+'_survival']=x.mean()
            entry=dict(**details,arm=p,survived=x.sum(),fraction=x.mean(),lost_early=((z[p+'_later_loss']>0) & (z[p+'_later_loss']<=60)).sum())
            k=('thin' if p in ('neither','after') else 'full') if c.timing else p
            entry.update({'switch_'+key:z[k+'_'+key].mean() for key in (*HEAD,'mid_stock')})
            entry.update({key:z[p+'_'+key].mean() for key in ('N_20','N_60',*('join_'+x for x in TAIL),*('post_'+x for x in TAIL))})
            series.append(entry)
        def contrast(name,a,b):
            d=(z[a+'_post_N']>0).astype(int)-(z[b+'_post_N']>0).astype(int)
            r[name]=d.mean();r[name+'_se']=d.sem()
            r[name+'_favored']=(d>0).sum();r[name+'_opposed']=(d<0).sum()
        if c.timing:
            for u,a,b in (('timing','before','after'),('total','both','neither'),('prior','before','neither'),('later','after','neither')):
                contrast(u,a,b)
        else:contrast('gap','early','late')
        totals.append(r)
    s=pd.DataFrame(totals)
    s.to_csv(path/'summary.csv',index=False)
    pd.DataFrame(series).to_csv(path/'profiles.csv',index=False)
    return s
def pilot():
    p=[]
    for x in (.1,.3,.5,.7,.9):
        for reset in (False,True):p.append(Setting(single(x),'one',reset=reset))
    for v in ('inter','DME'):
        for k in ('ends','full','no_middle'):
            p.append(Setting(fossil(v,k),v+'_'+k,origin='fossil'))
    return [(x,16,8) for x in p]
if __name__=='__main__':
    path=R/'pilot';p=pilot()
    if 'score' not in sys.argv:launch(path,p,PILOT,4)
    s=score(path,p)
    print(s[['label','theta','reset','early','late','neither','after','before','both','timing','gap']].round(3).to_string(index=False))