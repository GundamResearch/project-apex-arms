"""Order contrasts with explicit post-entry age structure (test L)."""
from cohorts import *
from concurrent.futures import ProcessPoolExecutor
import sys,time
import pandas as pd
R=OUT/'staged'
PILOT=21144937
@dataclass(frozen=True)
class Calendar:
    label:str='central'
    life:Life=Life()
    duration:int=4480
    scale:int=100
    style:str='ends'
    amplitude:float=1.
    f:float=.735
    w:World=BASELINE
    rule:Scheme=Scheme()
    shape:tuple=(25,13,13)
    @property
    def ticks(self):
        return tuple(int(round(v*self.life.gen)) for v in (100,self.duration,160))
@lru_cache(maxsize=1)
def get_model(w,style,shape,life):
    return Overlap(Individuals(w,designs()[style],shape),life)
@lru_cache(maxsize=1)
def course(c):
    q=get_model(c.w,c.style,c.shape,c.life)
    p,L,h=c.ticks
    return q,schedule(q.m,c.f,length=L,amp=c.amplitude,pre=p,h=h)
ITEMS=['N','x','sd','h','z','relative_kg','edge','a_x','a_h','a_z','sa_x','sa_h','sa_z','mature','mature_female','kg_ratio_current','x_mature_target','exposed','age_tick']
indices=[AGE_REPORT.index(x) for x in ITEMS]
KEYS=['updates','work','born','retained']+['pre_'+x for x in ['loss','minimum','stop',*ITEMS]]+[arm+'_'+k for arm in ('early','late') for k in ('loss','minimum','stop',*[period+'_'+item for period in ['switch','join','post'] for item in ITEMS])]
def replicate(c,root,token):
    q,u=course(c)
    pre,L,h=c.ticks
    seed=lambda k:make_seed(root,*token,k)
    s=q.initial(c.scale,seed(0),c.rule)
    y=q.travel(s,u[0],[pre],c.scale,seed(1),c.rule)
    def tally(t):return np.array([t.cycles,t.work,t.born,t.retained],np.int64)
    data=[y.lost,y.minimum,y.reproductive_loss,*y.obs[0,indices]]
    totals=tally(y)
    for j in range(2):
        z=q.travel(y.end,u[j+1],[L,2*L,2*L+h],c.scale,seed(2+j),c.rule)
        data.extend([z.lost,z.minimum,z.reproductive_loss,*z.obs[:,indices].ravel()])
        totals+=tally(z)
    return np.array([*totals,*data])
def dest(path,j,first):return path/f'case_{j:03d}_{first:05d}.npz'
def worker(args):
    path,seed,j,c,first,size=args
    f=dest(path,j,first)
    meta=f.with_suffix('.json')
    if f.exists() and meta.exists() and get(meta)['sha256']==sha(f):return
    begin=time.perf_counter()
    z=np.stack([replicate(c,seed,(j,i)) for i in range(first,first+size)])
    assert z.shape==(size,len(KEYS))
    with f.with_suffix('.tmp').open('wb') as h:np.savez_compressed(h,data=z)
    f.with_suffix('.tmp').replace(f)
    put(meta,dict(first=first,n=size,seed=seed,done=utc(),elapsed=time.perf_counter()-begin,sha256=sha(f)))
def run(path,cases,seed,njobs=12):
    age_lib(has_simd());addon(has_simd());lib(has_simd())
    t=time.perf_counter()
    path.mkdir(exist_ok=True,parents=True)
    put(path/'plan.json',dict(seed=seed,variables=KEYS,config=[dict(index=j,n=n,batch=ch,gen=c.life.gen,ticks=c.ticks,**asdict(c)) for j,(c,n,ch) in enumerate(cases)]))
    groups=[(path,seed,j,c,i,ch) for j,(c,n,ch) in enumerate(cases) for i in range(0,n,ch)]
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',njobs))) as pool:
        for j,v in enumerate(pool.map(worker,groups)):
            if j%5==0 or j+1==len(groups):print(j+1,len(groups),round(time.perf_counter()-t,3),flush=True)
    put(path/'clock.json',dict(jobs=len(groups),done=utc(),elapsed=time.perf_counter()-t))
def read_one(path,j,c,n,ch):
    vals=[]
    for i in range(0,n,ch):
        f=dest(path,j,i)
        assert get(f.with_suffix('.json'))['sha256']==sha(f)
        with np.load(f) as h:vals.append(h['data'])
    return pd.DataFrame(np.concatenate(vals),columns=KEYS)
def analyze(path,cases):
    data=[];life=[]
    for j,(c,n,ch) in enumerate(cases):
        z=read_one(path,j,c,n,ch)
        assert len(z)==n
        u=z.early_loss<0;v=z.late_loss<0
        for tag in ('early','late'):
            assert (z[tag+'_loss'].lt(0)==z[tag+'_post_N'].gt(0)).all()
        g=u.astype(float)-v.astype(float);a=z.early_stop<0;b=z.late_stop<0
        f,L,h=c.ticks
        r=dict(id=j,label=c.label,spectrum=c.style,k=c.scale,f=c.f,amp=c.amplitude,duration=c.duration,
            L=L,pre_ticks=f,h_ticks=h,age_count=len(c.life.nodes),gen=c.life.gen,n=n,prepared=(z.pre_loss<0).sum(),
            early=u.sum(),late=v.sum(),gap=g.mean(),se=g.sem(),both=(u&v).sum(),
            inactive_gap=(a.astype(float)-b.astype(float)).mean(),
            died_in_second=((z.late_loss>L)&(z.late_loss<=2*L)).sum(),**asdict(c.life))
        r.update({i:z[i].sum() for i in ('updates','work','born','retained')})
        r.update({i:z[i].mean() for i in KEYS if i.startswith(('early_','late_','pre_')) and not i.endswith(('loss','stop'))})
        for key in ['x','a_x','relative_kg','a_h','a_z','kg_ratio_current']:
            t=z[f'late_post_{key}']-z[f'early_post_{key}']
            r['diff_'+key]=t.mean();r['se_'+key]=t.sem()
        data.append(r)
        for i,v in enumerate(c.life.history):
            life.append(dict(id=j,label=c.label,age_class=i,relative_t=c.life.nodes[i],fraction=v[0],exposed=v[1],neutral_survival=1.-np.exp(v[2]) if i+1<len(c.life.nodes) else 0.,neutral_fecundity=v[3],neutral_share=c.life.l[i]/c.life.l.sum()))
    x=pd.DataFrame(data);x.to_csv(path/'summary.csv',index=False)
    pd.DataFrame(life).to_csv(path/'age_scheme.csv',index=False)
    return x
def pilot_plan():
    a=[]
    for L in [70,1120,4480]:
        for v in ['A','NoXM']:
            for relief in (0.,.75):
                a.append(Calendar(life=Life(growth=v,juvenile_relief=relief),duration=L))
        a.append(Calendar(style='log',duration=L))
    a.extend([
        Calendar('later',Life(entry=.4)),
        Calendar('allometry',Life(allometry_h=.06,allometry_z=-.04)),
        Calendar('growth_charge',Life(growth_cost=.5)),
        Calendar('many',scale=250),
        Calendar('retention',Life(retention=.85)),
    ])
    return [(c,8,4) for c in a]
if __name__=='__main__':
    a=pilot_plan();dest_p=R/'pilot'
    if 'score' not in sys.argv:run(dest_p,a,PILOT,4)
    z=analyze(dest_p,a)
    print(z[['label','growth','juvenile_relief','spectrum','duration','prepared','early','late','early_switch_N','late_switch_N','late_switch_a_x','late_switch_a_h']].round(3).to_string(index=False))