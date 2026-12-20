"""Ecological order with heritable and residual variation separated.
Outcome: presence, eligibility to mate, quantitative change and variance.
"""
from quantitative import *
from design import designs,envelope
import time,sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
R=OUT/'tempo'
PSEED=123431277
@dataclass(frozen=True)
class Trial:
    w:World=BASELINE
    rule:Scheme=Scheme()
    style:str='ends'
    scale:int=100
    duration:int=70
    f:float=.735
    amp:float=1.
    pre:int=100
    h:int=160
    shape:tuple=(33,17,17)
def pilot():
    for L in (70,280,1120,4480):
        for r in (Scheme(),Scheme(new_ratio=.01),Scheme(strength=2.),Scheme(mode='pooled')):
            yield Trial(rule=r,duration=L)
        for scale in [50,250]:
            yield Trial(scale=scale,duration=L)
        for v in [.65,.80]:
            yield Trial(f=v,duration=L)
        for u in (1.5,2.):
            yield Trial(amp=u,duration=L)
        yield Trial(style='log',duration=L)
    for method in ('female','harmonic'):
        yield Trial(rule=Scheme(mode=method),duration=1120)
@lru_cache(maxsize=1)
def get_model(w,style,shape):
    return Quantitative(Individuals(w,designs()[style],shape))
@lru_cache(maxsize=1)
def settings(c):
    q=get_model(c.w,c.style,c.shape)
    return q,schedule(q.m,c.f,c.duration,c.amp,pre=c.pre,h=c.h)
OBS=[0,1,2,3,4,6,9,14,15,16,17,18,19,20,21]
LABELS=[REPORT[u] for u in OBS]
FIELDS=['updates','work']+['prefix_'+x for x in ['loss','breeding','minimum',*LABELS]]+[arm+'_'+k for arm in ('early','late') for k in ['loss','breeding','minimum']+[name+'_'+period for period in ('half','join','post') for name in LABELS]]
def one(case,root,token):
    q,seq=settings(case)
    sd=lambda j:make_seed(root,*token,j)
    u=case.scale;m=case.rule;L=case.duration
    p=q.initial(u,sd(0),m)
    a=q.travel(p,seq[0],[case.pre],u,sd(1),m)
    steps=a.cycles;work=a.work
    data=[a.extinct,a.reproductive_loss,a.minimum,*a.obs[0,OBS]]
    for j,series in enumerate(seq[1:]):
        z=q.travel(a.end,series,[L,2*L,2*L+case.h],u,sd(j+2),m)
        data.extend([z.extinct,z.reproductive_loss,z.minimum,*z.obs[:,OBS].ravel()])
        steps+=z.cycles
        work+=z.work
    return np.array([steps,work,*data])
def filename(dir,j,first):return dir/f'case_{j:04d}_{first:05d}.npz'
def job(config):
    dest,case,j,first,num,seed=config
    path=filename(dest,j,first)
    manifest=path.with_suffix('.json')
    if path.exists() and manifest.exists():
        m=get(manifest)
        assert m['seed']==seed and m['n']==num
        if m['sha256']==sha(path):return
    t=time.perf_counter()
    a=np.stack([one(case,seed,(j,r)) for r in range(first,first+num)])
    with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,data=a)
    path.with_suffix('.tmp').replace(path)
    put(manifest,dict(case=j,seed=seed,first=first,n=num,steps=int(a[:,0].sum()),work=int(a[:,1].sum()),elapsed=time.perf_counter()-t,done=utc(),sha256=sha(path)))
def launch(dest,plan,seed,jobs=10):
    addon(has_simd());lib(has_simd())
    dest.mkdir(exist_ok=True,parents=True)
    put(dest/'plan.json',dict(seed=seed,fields=FIELDS,cases=[dict(config=asdict(c),n=n,chunk=ch) for c,n,ch in plan]))
    todo=[]
    for j,(c,n,ch) in enumerate(plan):
        assert n%ch==0
        for m in range(0,n,ch):todo.append((dest,c,j,m,ch,seed))
    t=time.perf_counter()
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',jobs))) as pool:
        for j,f in enumerate(pool.map(job,todo)):
            if j%10==0 or j+1==len(todo):print(j+1,len(todo),round(time.perf_counter()-t,2),flush=True)
    put(dest/'clock.json',dict(cases=len(plan),elapsed=time.perf_counter()-t,done=utc()))
def collect(dest,j,n,ch):
    z=[]
    for m in range(0,n,ch):
        p=filename(dest,j,m)
        assert sha(p)==get(p.with_suffix('.json'))['sha256']
        with np.load(p) as e:z.append(e['data'])
    y=np.concatenate(z)
    assert len(y)==n
    return pd.DataFrame(y,columns=FIELDS)
def report(d):
    a=d.early_loss<0;b=d.late_loss<0
    sex=(d.early_breeding<0).astype(float)-(d.late_breeding<0).astype(float)
    gap=a.astype(float)-b.astype(float)
    r=dict(n=len(d),pre_survived=int((d.prefix_loss<0).sum()),early=int(a.sum()),late=int(b.sum()),both=int((a&b).sum()),
        gap=gap.mean(),se=gap.sem(),sex_gap=sex.mean(),work=int(d.work.sum()),updates=int(d.updates.sum()))
    for k in d:
        if k.startswith(('early_','late_','prefix_')) and not k.endswith(('loss','breeding')):
            r[k]=d[k].mean()
    for step in ('half','join','post'):
        for label in ('N','x','relative_kg','a_x','a_h','a_z','sd','sa_x'):
            z=d[f'late_{label}_{step}']-d[f'early_{label}_{step}']
            r[f'diff_{label}_{step}']=z.mean()
            r[f'se_{label}_{step}']=z.sem()
    return r
def analyze(dest,plan):
    rows=[]
    for j,(c,n,ch) in enumerate(plan):
        rec=collect(dest,j,n,ch)
        key={k:v for k,v in asdict(c).items() if k not in ('w','rule','shape')}
        rows.append(dict(id=j,**key,**asdict(c.rule),**report(rec)))
    t=pd.DataFrame(rows)
    t.to_csv(dest/'summary.csv',index=False)
    return t
def run_pilot():
    dest=R/'pilot';plan=[(x,16,8) for x in pilot()]
    if 'score' not in sys.argv:launch(dest,plan,PSEED,6)
    d=analyze(dest,plan)
    print(d[['style','mode','f','amp','scale','new_ratio','strength','duration','early','late','diff_x_post','diff_a_x_post','late_x_half','late_sa_x_half']].round(4).to_string(index=False))
if __name__=='__main__':run_pilot()