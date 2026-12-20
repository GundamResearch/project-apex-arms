"""AF. All measured stages agree at the reference. Direct individual trajectories."""
from hidden import *
from quantitative import REPORT,lib
from lineages import MEAS,make_seed
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from time import perf_counter
import os
DEST=OUT/'hidden'
SEEDS=[245810407+4231*j for j in range(8)]
MASTER=473287031
SIZE=16
STEPS=[1,20,70,140,280,560,840,1120,1680,2240,3360,4480]
OBS=[REPORT.index(t) for t in MEAS]
RHO=[.05,.1,.15,.25,.50,.75]
def worlds():
    for i,s in enumerate(SEEDS):
        for j,w in enumerate(envelope(3,s)):yield 8*i+j,w
def gradients():
    rows=[]
    for j,w in [(-1,BASELINE),*worlds()]:
        for style in ('ends','log'):
            a=Factorization(basis(w,designs()[style]))
            c,u,v=components(a);g=c+u+v
            for l,f in enumerate(GRID):
                rows.append(dict(world=j,style=style,f=f,encounter_and_cost=c[l],reach=u[l],control=v[l],g=g[l],
                    threshold=g[l]/(v[l] if g[l]>=0 else u[l]),
                    **{'rho'+str(int(100*t)):int((g[l]-v[l]*t<0) and (g[l]-u[l]*t>0)) for t in RHO}))
    q=pd.DataFrame(rows)
    q.to_csv(DEST/'rates.csv',index=False)
    t=q[q.world>=0].groupby('style')
    s=t[['rho'+str(int(100*t)) for t in RHO]].sum()
    s['total']=t.size()
    s.to_csv(DEST/'ambiguous.csv')
    return s
@dataclass(frozen=True)
class Setting:
    name:str
    world:int=-1
    w:World=BASELINE
    f:float=.735
    rho:float=.25
    shape:str='symmetric'
    spread:bool=False
    n:int=384
    def arms(self):
        r=self.rho;a=self.shape
        return dict(down=Hidden(0.,r,a),up=Hidden(r,0.,a),**(dict(neither=Hidden(),both=Hidden(r,r)) if self.name=='anchor' else {}))
@lru_cache(maxsize=1)
def settings():
    v=[Setting('anchor',n=1024)]
    for rho in [.10,.15,.5]:v.append(Setting('vary',rho=rho,n=512))
    for shape in ['high','low']:v.append(Setting('skew',shape=shape))
    v.append(Setting('spread',spread=True))
    for f in [.65,.7,.72,.76,.8]:v.append(Setting('flank',f=f,n=256))
    for j,w in worlds():
        if j%8>=4:continue
        a=Factorization(basis(w,designs()['log']))
        c,u,b=components(a)
        g=c+u+b;t=np.minimum(.25*b-g,g-.25*u)
        for key,f in [('fixed',.735),('targeted',float(GRID[np.argmax(t)]))]:v.append(Setting(key,j,w,f,n=64))
    return v
@lru_cache(maxsize=2)
def prepare(c):
    a=Factorization(basis(c.w,designs()['log']))
    modes=[engine(a,h) for h in c.arms().values()]
    seq=forcing(modes[0].m,c.f,STEPS[-1])
    slope=[h.slope(a,c.f) for h in c.arms().values()]
    return modes,seq,slope
def path(i,first):
    f=DEST/f'AF_{i:03d}_{first:04d}'
    return f.with_suffix('.npz'),f.with_suffix('.json')
def job(item):
    i,first=item
    f,m=path(*item)
    if f.exists() and m.exists() and sha(f)==get(m)['sha']:return
    c=settings()[i];q,k,slope=prepare(c)
    start=perf_counter()
    results=[];work=[];bodies=[]
    for r in range(first,first+SIZE):
        rule=Scheme()
        key=lambda *v:make_seed(MASTER,i,r,*v)
        u=q[0].initial(100,key(0),rule if c.spread else replace(rule,initial=0.,residual=0.))
        p=Patch(u.bodies,.78*k[0,:,None]*q[0].m.m.src,u.additive,u.sex)
        if c.spread:t0=0;cost=0
        else:
            assert np.max(abs(p.bodies))<1.e-15
            a=q[0].travel(p,k[:1],[1],100,key(1),rule)
            t0=1;cost=a.work;p=a.end
        for j,sim in enumerate(q):
            z=sim.travel(p,k[t0:],np.array(STEPS)-t0,100,key(j+2),rule)
            results.append(z.obs[:,OBS])
            work.append([z.cycles+int(t0 and j==0),z.work+cost,z.extinct+t0 if z.extinct>=0 else -1,z.minimum])
            if c.name=='anchor':bodies.append(z.end.bodies)
            cost=0
    v=np.stack(results).reshape(SIZE,len(q),len(STEPS),len(OBS))
    d=np.array(work,dtype=np.int64).reshape(SIZE,len(q),4)
    if not c.spread:np.testing.assert_allclose(v[:,:,0],np.broadcast_to(v[:,:1,0],v[:,:,0].shape),equal_nan=True)
    np.testing.assert_array_equal(v[:,:,-1,0]>0,d[:,:,2]<0)
    temp=f.with_suffix('.tmp')
    with temp.open('wb') as h:np.savez_compressed(h,values=v,counts=d,bodies=np.concatenate(bodies) if bodies else np.empty((0,3)),
             offset=np.cumsum([0,*[len(u) for u in bodies]]))
    temp.replace(f)
    put(m,dict(sha=sha(f),cost=perf_counter()-start,done=utc(),g=slope))
def read(i):
    c=settings()[i];parts=[];slopes=[]
    for r in range(0,c.n,SIZE):
        f,m=path(i,r)
        info=get(m);assert info['sha']==sha(f);slopes.append(info['g'])
        with np.load(f) as h:parts.append((h['values'],h['counts']))
    np.testing.assert_allclose(slopes,np.tile(slopes[0],(len(slopes),1)),rtol=1.e-10)
    return *[np.concatenate(u) for u in zip(*parts)],slopes[0]
def animals(r,k):
    f,m=path(0,r//SIZE*SIZE);assert get(m)['sha']==sha(f)
    j=r%SIZE*4+k
    with np.load(f) as h:
        x,y=h['offset'][j:j+2]
        return h['bodies'][x:y].copy()
def mean(q):return np.mean(q) if len(q) else np.nan
def stderr(q):return np.std(q,ddof=1)/np.sqrt(len(q)) if len(q)>1 else np.nan
def score():
    rows=[];pairs=[]
    for i,c in enumerate(settings()):
        y,cost,g=read(i)
        for j,t in enumerate(STEPS):
            tag=dict(case=i,design=c.name,world=c.world,f=c.f,rho=c.rho,shape=c.shape,n=c.n,step=t)
            group=[]
            for k,(key,h) in enumerate(c.arms().items()):
                a=y[:,k,j]
                live=a[:,0]>0
                x=a[live,1]
                row=dict(**tag,arm=key,rate=g[k],r_p=h.first,r_q=h.second,survivors=int(live.sum()),mean_N=a[:,0].mean(),
                         larger=int((x>0).sum()),se=stderr(x),updates=int(cost[:,k,0].sum()) if t==STEPS[-1] else 0,
                         work=int(cost[:,k,1].sum()) if t==STEPS[-1] else 0)
                for l,m in enumerate(MEAS[1:]):row[m]=mean(a[live,l+1])
                row['kg']=row['relative_kg']*M0
                for n in (5,25,50,75,95):row['x'+str(n)]=float(np.percentile(x,n)) if len(x) else np.nan
                rows.append(row);group.append(row)
            a,b=group[:2]
            l=y[:,0,j,1];r=y[:,1,j,1]
            both=np.isfinite(l+r);diff=(r-l)[both]
            pairs.append(dict(**tag,down=a['x'],up=b['x'],g_down=g[0],g_up=g[1],lo_kg=a['kg'],hi_kg=b['kg'],gap=b['x']-a['x'],
                opposed=int(a['x']<0<b['x']),initial=int(g[0]<0<g[1]),retained=int(min(a['survivors'],b['survivors'])>=.90*c.n),
                paired_mean=mean(diff),paired_se=stderr(diff),joint=int(both.sum()),down_n=a['survivors'],up_n=b['survivors'],
                lower_larger=int((diff<0).sum()),opposite_replicates=int(((l<0)&(r>0)).sum())))
    a,b=pd.DataFrame(rows),pd.DataFrame(pairs)
    a.to_csv(DEST/'summary.csv',index=False);b.to_csv(DEST/'contrasts.csv',index=False)
    t=b[b.step==4480]
    u=t[t.world<0]
    w=t[t.world>=0].copy()
    w['success']=w.retained*w.gap.gt(0)
    out=w.groupby('design').agg(n=('case','size'),initial=('initial','sum'),terminal=('opposed','sum'),passed=('success','sum'),
          median=('gap','median'),mean=('gap','mean'),qualified=('retained','sum'))
    out.to_csv(DEST/'transfer.csv')
    x=u.iloc[0];s=pd.read_csv(DEST/'ambiguous.csv',index_col=0)
    status=dict(AF1=bool(s.loc['log','rho25']/s.loc['log','total']>=.05),AF2=bool(x.opposed and x.retained and x.gap>.03),
          AF3=bool(out.loc['fixed','passed']>=24),AF4=bool((abs(u[u.design=='skew'].gap-x.gap)<.035).all()),
          updates=int(a.updates.sum()),work=int(a.work.sum()),starts=int(t.n.sum()),branches=int(a[a.step==4480].n.sum()))
    put(DEST/'decisions.json',status)
    print(u[['design','f','rho','shape','n','down','up','gap','lo_kg','hi_kg','joint']].round(4).to_string(index=False))
    print(out);print(s);print(status)
def main():
    DEST.mkdir(exist_ok=True)
    if 'check' not in sys.argv:
        start=perf_counter()
        hidden_lib(has_simd());addon(has_simd());lib(has_simd());direct_lib(has_simd())
        cases=settings()
        nj=int(os.getenv('APEX_JOBS',12))
        put(DEST/'plan.json',dict(seed=MASTER,world_seeds=SEEDS,cases=[dict(**asdict(c),arms={k:asdict(h) for k,h in c.arms().items()}) for c in cases],
            times=STEPS,values=MEAS,diag=['updates','work','extinction','min_N']))
        audit_h(1024).to_csv(DEST/'audit.csv',index=False)
        print(gradients(),flush=True)
        jobs=[(i,r) for i,c in enumerate(cases) for r in range(0,c.n,SIZE)]
        with ProcessPoolExecutor(nj) as p:
            for i,_ in enumerate(p.map(job,jobs),1):
                if i%8==0 or i==len(jobs):print(i,len(jobs),round(perf_counter()-start,2),flush=True)
        put(DEST/'clock.json',dict(workers=nj,wall=perf_counter()-start,done=utc()))
    score()
if __name__=='__main__':main()
