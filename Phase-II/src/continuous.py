"""Y. Revisit T with direct continuous evaluation, then vary one number
in all 88 hunting cells. Earlier T streams are reused only where specified.
"""
from lineages import *
from exact_body import direct,direct_lib,audit
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import brentq
from scipy.special import logit
from lineage_score import pair
from dataclasses import dataclass,replace
Y=OUT/'continuous'
SEED_Y=274417691
DELTA=.0085
BATCH=16
@dataclass(frozen=True)
class Task:
    kind:str
    source:int
    label:str
    c:History
    count:int
    names:tuple
    arm_ids:tuple
    def save(self):return self.kind=='transfer' and self.label=='anchor'
def make_cases():
    for j,(label,c,choices,n,b) in enumerate(plan()):
        if label in ('fine','weak','ordered'):continue
        names=tuple(tag(choices,k) for k in range(len(choices)))
        ids=tuple(range(len(names)))
        if j>=10:
            names=names[1:];ids=ids[1:]
        yield Task('transfer',j,label,replace(c,steps=4480),n,names,ids)
    for f,n in ((.730,2048),(.705,512),(.715,512),(.720,512),(.725,512),(.735,512),(.740,512),(.750,512)):
        yield Task('single',-1,'fixed',History(f=f,steps=8960 if f==.73 else 4480,style='log'),n,
            ('single_down','single_up'),(0,1))
    for f in [.730,.735]:
        yield Task('single',-1,'spread',History(f=f,spread=True,style='log'),512,('single_down','single_up'),(0,1))
def times(c):return sorted(set([1,4,16,32,70,140,280,420,560,840,1120,1400,1680,1960,2240,2800,3360,3920,4480,c.steps]))
def value(a,name):
    if name in ('base','repeat'):return a.t
    if name.startswith('single'):
        t=a.t+(DELTA if name.endswith('down') else -DELTA)
        b=a.bounds('label')
        assert np.all((t>b.lower)&(t<b.upper)) and np.all((a.t-.5*a.s)*(t-.5*a.s)>0.)
        return t
    k,side=name.split('_')
    b=a.bounds(k);t=b.upper if side=='down' else b.lower
    return .9*t+(1.-.9)*a.t
@lru_cache(maxsize=2)
def prepare(case):
    c=case.c
    a=Factorization(basis(c.w,designs()[c.style]))
    q=direct(a,a.t);profile=forcing(q.m,c.f,c.steps)
    ts=times(c)
    slope=a.slope(*a.inputs(c.f))
    arms=[];stats=[]
    for name in case.names:
        t=value(a,name)
        arms.append(direct(a,t))
        ok=abs(np.exp(-t)*np.exp(t-a.s)-np.exp(-a.s))
        stats.append(dict(arm=name,gradient=float(slope.value(a.s,t)),log_shift=float(abs(t-a.t).max()),
                    product_error=float(ok.max()),p_min=float(np.exp(-t).min()),p_max=float(np.exp(-t).max()),
                    q_min=float(np.exp(t-a.s).min()),q_max=float(np.exp(t-a.s).max())))
    return q,arms,profile,np.array(ts),stats
def run(case,i,r):
    c=case.c
    q,arms,profile,ts,infos=prepare(case)
    head=(SEED_T,case.source) if case.kind=='transfer' else (SEED_Y,i)
    key=lambda *args:make_seed(*head,r,*args)
    rule=Scheme()
    s=q.initial(c.scale,key(0),rule if c.spread else replace(rule,initial=0.,residual=0.))
    p=Patch(s.bodies,.78*profile[0,:,None]*q.m.m.src,s.additive,s.sex)
    if c.spread:
        off=0;own=0
    else:
        assert np.max(abs(s.bodies))<1.e-15
        pre=q.travel(p,profile[:1],[1],c.scale,key(1),rule)
        off=1;own=pre.work;p=pre.end
    curves=[];info=[];bodies=[]
    for arm,k in zip(arms,case.arm_ids):
        t=arm.travel(p,profile[off:],ts-off,c.scale,key(2+k),rule)
        curves.append(t.obs[:,INDEX])
        bodies.append(t.end.bodies if case.save() else np.empty((0,3)))
        info.append([t.work+own,t.cycles+(off if not info else 0),t.extinct+off if t.extinct>=0 else -1,t.minimum])
        own=0
    return np.array(curves),np.array(info),bodies
def where(i,r):
    f=Y/f'continuous_{i:03d}_{r:04d}'
    return f.with_suffix('.npz'),f.with_suffix('.json')
def job(item):
    case,i,r=item
    f,mt=where(i,r)
    if mt.exists() and f.exists() and get(mt)['hash']==sha(f):return
    start=perf_counter()
    rows=[run(case,i,t) for t in range(r,r+BATCH)]
    samples=[x for v in rows for x in v[2]]
    content=dict(curves=np.stack([x[0] for x in rows]),diag=np.stack([x[1] for x in rows]),
        bodies=np.concatenate(samples),offset=np.cumsum([0,*[len(x) for x in samples]]))
    f0=f.with_suffix('.tmp')
    with f0.open('wb') as z:np.savez_compressed(z,**content)
    f0.replace(f)
    put(mt,dict(hash=sha(f),cost=perf_counter()-start,wall=utc(),i=i,first=r,arms=prepare(case)[-1]))
def read(i,case):
    meta=[];parts=[]
    for r in range(0,case.count,BATCH):
        f,mt=where(i,r)
        z=get(mt)
        assert z['hash']==sha(f)
        meta.append(z['arms'])
        with np.load(f) as x:parts.append((x['curves'],x['diag']))
    assert all(m==meta[0] for m in meta)
    v,d=[np.concatenate(y) for y in zip(*parts)]
    assert np.array_equal(v[:,:,-1,0]>0,d[:,:,2]<0)
    if not case.c.spread:np.testing.assert_allclose(v[:,:,0],np.broadcast_to(v[:,:1,0],v[:,:,0].shape),equal_nan=True)
    return v,d,meta[0]
def body_at(i,case,r,k):
    assert case.save()
    f,mt=where(i,r//BATCH*BATCH)
    assert sha(f)==get(mt)['hash']
    with np.load(f) as z:
        p=(r%BATCH)*len(case.names)+k
        a,b=z['offset'][p:p+2]
        return z['bodies'][a:b]
def assess():
    rows=[];pairs=[]
    des=list(make_cases())
    for i,case in enumerate(des):
        y,info,stats=read(i,case)
        c=case.c;count=len(y)
        ctx=dict(case=i,source=case.source,kind=case.kind,panel=case.label,spectrum=c.style,f=c.f,n=count)
        for d,t in enumerate(times(c)):
            z=y[:,:,d,:]
            group=[]
            for k,name in enumerate(case.names):
                u=z[:,k,:];live=u[:,0]>0
                x=u[live,1]
                row=dict(**ctx,steps=t,**stats[k],survivors=int(live.sum()),mean_N=u[:,0].mean(),larger=len(x[x>0]),
                      se_x=x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.nan,
                      work=int(info[:,k,0].sum()) if t==c.steps else 0,updates=int(info[:,k,1].sum()) if t==c.steps else 0)
                for j,m in enumerate(MEAS[1:]):row[m]=u[live,j+1].mean() if len(x) else np.nan
                for quant in (5,10,25,50,75,90,95):row[f'Q{quant}']=np.percentile(x,quant) if len(x) else np.nan
                row['kg_mean']=row['relative_kg']*M0
                row['kg_geo']=M0*np.exp(row['x'])
                group.append(row);rows.append(row)
            for k in range(0,len(case.names),2):
                arm=case.names[k];kind=arm.split('_')[0] if arm!='base' else 'null'
                a,b=group[k:k+2]
                r=pair(z[:,:,1],k,k+1)
                pairs.append(dict(**ctx,steps=t,contrast=kind,**r,g_down=a['gradient'],g_up=b['gradient'],
                    x_down=a['x'],x_up=b['x'],kg_down=a['kg_mean'],kg_up=b['kg_mean'],gap=b['x']-a['x'],
                    n_down=a['survivors'],n_up=b['survivors'],opposed=int(a['x']<0.<b['x'])))
    f=pd.DataFrame(rows);p=pd.DataFrame(pairs)
    f.to_csv(Y/'metrics.csv',index=False);p.to_csv(Y/'pairs.csv',index=False)
    t=pd.read_csv(TROOT/'transfer/paired.csv')
    comp=p[p.steps.eq(4480)&(p.source>=0)].merge(t[t.steps.eq(4480)].add_prefix('grid_'),left_on=['source','contrast'],right_on=['grid_case','grid_contrast'],validate='one_to_one')
    comp['gap_error']=comp.grid_gap-comp.gap
    comp['classification_changed']=(comp.opposed!=comp.grid_different_signs).astype(int)
    comp.to_csv(Y/'grid_check.csv',index=False)
    anchor=comp[comp.panel=='anchor'].set_index(['spectrum','contrast'])
    worlds=comp[comp.source>=10]
    x=anchor.loc[('ends','label')]
    y=anchor.loc[('log','local')]
    z=p[(p.steps==4480)&(p.kind=='single')&(p.panel=='fixed')].set_index('f')
    v=z.loc[.73]
    test=dict(Y1=bool(x.opposed and x.gap>.10 and y.opposed and y.gap>.06),
              Y2=bool(max(abs(x.gap_error),abs(y.gap_error))<.035 and worlds.gap_error.abs().median()<.035),
              Y3=bool(v.opposed and v.gap>.01 and v.n_down==v.n_up==v.n),
              Y4=bool(z.loc[.705].g_up>0>z.loc[.705].g_down and z.loc[.705].x_up<0),
              worlds_flipped=int(worlds.classification_changed.sum()),mean_gap_change=float(worlds.gap_error.abs().mean()),
              median_gap_change=float(worlds.gap_error.abs().median()),work=int(f.work.sum()),updates=int(f.updates.sum()),
              runs=int(sum(e.count*len(e.names) for e in des)),replay_starts=int(sum(e.count for e in des if e.kind=='transfer')),
              new_starts=int(sum(e.count for e in des if e.kind=='single')),max_error=float(f.product_error.max()))
    put(Y/'decisions.json',test)
    print(anchor[['x_down','x_up','gap_error','gap','n_down','n_up']].round(5).to_string())
    print(z[['g_down','g_up','x_down','x_up','gap','se','n_down','n_up']].round(5).to_string())
    print(test)
def launch_y():
    Y.mkdir(exist_ok=True)
    des=list(make_cases())
    n=int(os.getenv('APEX_JOBS',16))
    t=perf_counter()
    direct_lib(has_simd());addon(has_simd());lib(has_simd())
    if 'check' not in sys.argv:
        put(Y/'plan.json',dict(cases=[asdict(c) for c in des],seed=SEED_Y,earlier=SEED_T,delta=DELTA,
            outputs=MEAS,diag=['work','updates','loss','minimum'],workers=n))
        jobs=[(c,i,r) for i,c in enumerate(des) for r in range(0,c.count,BATCH)]
        with ProcessPoolExecutor(n) as p:
            for i,_ in enumerate(p.map(job,jobs),1):
                if i%8==0 or i==len(jobs):print(i,len(jobs),round(perf_counter()-t,2),flush=True)
        put(Y/'clock.json',dict(wall=perf_counter()-t,done=utc(),workers=n))
    assess()
if __name__=='__main__':
    if 'test' in sys.argv:
        c=list(make_cases())
        for i in [0,2,len(c)-1]:
            q,arms,profile,ts,meta=prepare(c[i]);print(i,c[i].names,[a['gradient'] for a in meta],q.m.bounds)
        print(len(c))
    else:launch_y()