"""AI. Matched one-off hunts at several body sizes. Distinct adult lineages.
All probes are imposed comparisons. No fossil estimate of a hunting probability.
"""
from probes import *
from lineages import MEAS,REPORT,Scheme,Patch,make_seed,forcing,lib
from dataclasses import replace,asdict
from population import World
from mechanics import M0
from axes import GRID
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from scipy.special import logit
import os,sys
SEEDS=[471017119+2399*i for i in range(8)]
MASTER=622725011
UNIT=16
STEPS=[1,20,70,140,280,560,840,1120,1680,2240,3360,4480]
OBS=[REPORT.index(v) for v in MEAS]
def worlds():
    for b,s in enumerate(SEEDS):
        for i,w in enumerate(envelope(3,s)):yield 8*b+i,w
def measure(a,ch,C,A,B):
    x,y=slopes(ch)
    return C+x*A+y*B
def study():
    parts=[];checks=[]
    for i,w in [(-1,BASELINE),*worlds()]:
        a=Factorization(basis(w,designs()['log']))
        C,A,B=components(a)
        for key,dev in [(key,False) for key in OBSERVATIONS]+[('two',True)]:
            y=np.vstack([np.zeros(3),probe_body(a,key,dev)])
            pp=law(a,key,1.,'down',dev)
            qq=law(a,key,1.,'up',dev)
            lower=measure(a,pp,C,A,B);upper=measure(a,qq,C,A,B)
            center=C+(A+B)/2
            g=-A*abs(kernel(0.,pp[0][0]))+B*abs(kernel(0.,pp[1][0]))
            np.testing.assert_allclose(upper-lower,g,atol=3.e-13)
            err=np.max(abs(np.asarray(curve(a,pp,y))-np.asarray(curve(a,qq,y))))
            check_y=np.array([[-2.e-6,0.,0.],[2.e-6,0.,0.]])
            max_fd=0.
            for ch,ref in zip((pp,qq),(lower,upper)):
                Z=full(a,ch,check_y)
                E=Z[:,a.n:2*a.n]
                for f in [.5,.735,.8]:
                    j=int(np.argmin(abs(GRID-f)))
                    stock,n=a.inputs(f)
                    _,_,pay,_=a._parts(stock,n)
                    den=1.+w.interference*n+(E@stock)/Z[:,2*a.n+1]
                    value=w.survival+(1.-w.survival)*((E@pay)/(den*Z[:,2*a.n]))**w.selection
                    max_fd=max(max_fd,abs(float(np.diff(np.log(value))[0]/4.e-6)-ref[j]))
            assert max_fd<2.e-6 and err<1.e-13
            checks.append(dict(world=i,probe=key,developmental=int(dev),known=y.shape[0],cells=a.n,
                   passage=err,fd=max_fd,sensitivity_reach=abs(kernel(0.,pp[0][0])),sensitivity_control=abs(kernel(0.,pp[1][0]))))
            parts.append(pd.DataFrame(dict(world=i,probe=key,developmental=int(dev),f=GRID,C=C,A=A,B=B,center=center,
                    lo=lower,hi=upper,width=g,ambiguous=((lower<0.)&(upper>0.)).astype(int),
                    small=(g<.01).astype(int))))
    q=pd.concat(parts)
    q.to_csv(DEST/'gradient.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    dump(DEST/'probe_audit.csv',checks)
    v=q[q.world>=0].groupby(['probe','developmental']).agg(n=('width','size'),below_01=('small','sum'),ambiguous=('ambiguous','sum'),
        mid=('width','median'),floor=('width','min'),ceiling=('width','max'))
    v.to_csv(DEST/'probe_summary.csv')
    print(v.round(6).to_string(),flush=True)
    return v
@dataclass(frozen=True)
class Design:
    group:str
    probe:str
    n:int
    world:int=-1
    w:World=BASELINE
    f:float=.80
    eta:float=.90
    dev:bool=False
    spread:bool=False
    def arms(self):return ('down','up','central') if self.group=='anchor' else ('down','up')
    def save(self):return self.group=='anchor' or (self.f==.735 and self.group=='supply')
    def tag(self):
        return dict(group=self.group,probe=self.probe,world=self.world,f=self.f,n=self.n,eta=self.eta,
                 developmental=int(self.dev),spread=int(self.spread))
@lru_cache(maxsize=1)
def settings():
    z=[]
    for key in ['one','two','three']:z.append(Design('anchor',key,1024))
    for key in ['zero','close','either','other','fifth','half','extra']:z.append(Design('other',key,256))
    for key in ['one','two','three']:
        for f in [.735,.78,.82,.84]:z.append(Design('supply',key,256,f=f))
    z.extend([Design('milder','two',384,eta=.5),Design('shape','two',384,dev=True),Design('varied','two',384,spread=True)])
    for j,w in worlds():
        if j%8>=4:continue
        a=Factorization(basis(w,designs()['log']))
        c,u,v=components(a)
        t=GRID[np.argmin(abs(c+.5*(u+v)))]
        for key,f in [('fixed',.80),('targeted',float(t))]:z.append(Design(key,'two',64,j,w,f))
    return z
@lru_cache(maxsize=2)
def prepare(c):
    a=Factorization(basis(c.w,designs()['log']))
    q=direct(a,a.t)
    seq=forcing(q.m,c.f,STEPS[-1])
    C,A,B=components(a)
    i=int(np.argmin(abs(GRID-c.f)))
    assert abs(GRID[i]-c.f)<1.e-10
    sims=[];d=[];known=[]
    y=np.vstack([np.zeros(3),probe_body(a,c.probe,c.dev)])
    for key in c.arms():
        ch=law(a,c.probe,0.,'down',c.dev) if key=='central' else law(a,c.probe,c.eta,key,c.dev)
        sim=engine_i(a,ch)
        sims.append(sim)
        d.append(float(measure(a,ch,C,A,B)[i]))
        known.append(sim.m.evaluate(y))
    assert np.max(abs(np.array(known)-known[0]))<1.e-10
    assert d[0]<d[1]
    return q,sims,seq,d
def path(i,r):
    p=DEST/f'calibrated_{i:03d}_{r:04d}'
    return p.with_suffix('.npz'),p.with_suffix('.json')
def job(args):
    i,first=args
    f,j=path(*args)
    if f.exists() and j.exists() and get(j)['sha']==sha(f):return
    clock=perf_counter()
    c=settings()[i]
    q,sims,seq,d=prepare(c)
    rows=[];costs=[];samples=[]
    for r in range(first,first+UNIT):
        rule=Scheme()
        seed=lambda *v:make_seed(MASTER,c.world+1,r,*v)
        z=q.initial(100,seed(0),rule if c.spread else replace(rule,initial=0.,residual=0.))
        p=Patch(z.bodies,.78*seq[0,:,None]*q.m.m.src,z.additive,z.sex)
        if c.spread:t=0;work=0
        else:
            assert np.max(abs(p.bodies))<1.e-14
            pre=q.travel(p,seq[:1],[1],100,seed(1),rule)
            p=pre.end;t=1;work=pre.work
        for k,sim in enumerate(sims):
            y=sim.travel(p,seq[t:],np.array(STEPS)-t,100,seed(2,i,k),rule)
            rows.append(y.obs[:,OBS])
            costs.append([y.cycles+int(t and k==0),work+y.work,t+y.extinct if y.extinct>=0 else -1,y.minimum])
            if c.save():samples.append(y.end.bodies)
            work=0
    v=np.stack(rows).reshape(UNIT,len(sims),len(STEPS),len(OBS))
    if not c.spread:np.testing.assert_allclose(v[:,:,0],np.broadcast_to(v[:,:1,0],v[:,:,0].shape),equal_nan=True)
    dg=np.array(costs,dtype=np.int64).reshape(UNIT,len(sims),4)
    np.testing.assert_array_equal(v[:,:,-1,0]>0,dg[:,:,2]<0)
    tmp=f.with_suffix('.tmp')
    with tmp.open('wb') as h:np.savez_compressed(h,values=v,diag=dg,bodies=np.concatenate(samples) if samples else np.empty((0,3)),
         offset=np.cumsum([0,*[len(x) for x in samples]]))
    tmp.replace(f)
    put(j,dict(sha=sha(f),elapsed=perf_counter()-clock,rates=d,done=utc()))
def animals(i,r,k):
    c=settings()[i];assert c.save()
    f,j=path(i,r//UNIT*UNIT);assert sha(f)==get(j)['sha']
    t=r%UNIT*len(c.arms())+k
    with np.load(f) as h:
        a,b=h['offset'][t:t+2]
        v=h['bodies'][a:b].copy()
        assert len(v)==h['values'][r%UNIT,k,-1,0]
        return v
def read(i):
    c=settings()[i];parts=[];d=[]
    for r in range(0,c.n,UNIT):
        f,j=path(i,r);q=get(j);assert q['sha']==sha(f)
        d.append(q['rates'])
        with np.load(f) as y:parts.append((y['values'],y['diag']))
    np.testing.assert_allclose(d,np.tile(d[0],(len(d),1)),rtol=1.e-11)
    return *[np.concatenate(v) for v in zip(*parts)],d[0]
def mean(q):return np.mean(q) if len(q) else np.nan
def se(q):return np.std(q,ddof=1)/np.sqrt(len(q)) if len(q)>1 else np.nan
def score():
    rows=[];pairs=[];initial={}
    for i,c in enumerate(settings()):
        y,cost,g=read(i)
        if not c.spread:
            p=(c.world,c.f)
            if p not in initial:initial[p]=y[:,0,0]
            b=initial[p];n=min(len(y),len(b))
            np.testing.assert_allclose(b[:n],y[:n,0,0],atol=1.e-12)
        for j,step in enumerate(STEPS):
            info=dict(case=i,**c.tag(),step=step)
            group=[]
            for k,arm in enumerate(c.arms()):
                a=y[:,k,j];live=a[:,0]>0.;x=a[live,1]
                row=dict(**info,arm=arm,rate=g[k],survive=int(live.sum()),mean_N=a[:,0].mean(),larger=int((x>0).sum()),se=se(x),
                    updates=int(cost[:,k,0].sum()) if step==STEPS[-1] else 0,work=int(cost[:,k,1].sum()) if step==STEPS[-1] else 0)
                for l,m in enumerate(MEAS[1:]):row[m]=mean(a[live,l+1])
                for p in [5,25,50,75,95]:row['x'+str(p)]=float(np.percentile(x,p)) if len(x) else np.nan
                row['kg']=M0*row['relative_kg'];rows.append(row);group.append(row)
            a,b=group[:2]
            x=y[:,0,j,1];z=y[:,1,j,1];joint=np.isfinite(x+z);diff=(z-x)[joint]
            pairs.append(dict(**info,g_down=g[0],g_up=g[1],down=a['x'],up=b['x'],gap=b['x']-a['x'],lo_kg=a['kg'],hi_kg=b['kg'],
                n_down=a['survive'],n_up=b['survive'],joint=len(diff),paired=mean(diff),se=se(diff),positive=int((diff>0).sum()),
                opposed_pairs=int(((x<0)&(z>0)).sum()),bracketed=int(g[0]<0.<g[1]),opposed=int(a['x']<0.<b['x']),
                retained=int(len(diff)>=.9*c.n)))
    a,b=pd.DataFrame(rows),pd.DataFrame(pairs)
    a.to_csv(DEST/'summary.csv',index=False);b.to_csv(DEST/'contrasts.csv',index=False)
    v=b[b.step.eq(4480)]
    h=v[v.group.eq('anchor')].set_index('probe')
    m=v[v.world>=0].copy()
    m['pass']=m.gap.gt(0)*m.retained
    t=m.groupby('group').agg(scenarios=('case','size'),positive=('pass','sum'),initial=('bracketed','sum'),terminal=('opposed','sum'),
        complete=('retained','sum'),mean=('gap','mean'),median=('gap','median'))
    t.to_csv(DEST/'transfer.csv')
    p=pd.read_csv(DEST/'probe_summary.csv');x=p[p.developmental==0].set_index('probe')
    r=h.loc['two']
    status=dict(AI1=bool(r.opposed and r.gap>.025 and min(r.n_down,r.n_up)>.9*r.n),
        AI2_first=bool(h.loc['one'].gap>2*r.gap),AI2_add=bool(h.loc['three'].gap<=.5*r.gap),AI3=bool(t.loc['fixed','positive']>=24),
        AI4=bool(x.loc['two','below_01']>=.25*x.loc['two','n']),work=int(a.work.sum()),updates=int(a.updates.sum()),
        uses=int(v.n.sum()),unique_streams=1024+32*64,branches=int(a[a.step==4480].n.sum()))
    put(DEST/'decisions.json',status)
    print(v[v.world==-1][['probe','group','f','n','down','up','gap','lo_kg','hi_kg','se','joint']].round(5).to_string(index=False))
    print(status);print(t)
def start():
    DEST.mkdir(exist_ok=True)
    start=perf_counter();cases=settings()
    n=int(os.getenv('APEX_JOBS',12))
    if 'check' not in sys.argv:
        library(has_simd());direct_lib(has_simd());lib(has_simd())
        study()
        jobs=[(i,r) for i,c in enumerate(cases) for r in range(0,c.n,UNIT)]
        put(DEST/'plan.json',dict(cases=[asdict(c) for c in cases],seed=MASTER,scrambles=SEEDS,out=MEAS,obs=OBS,
            diag=['updates','work','extinction','minimum'],results=STEPS,probes=OBSERVATIONS,planned=sum(c.n*len(c.arms()) for c in cases)))
        if 'grid' in sys.argv:return
        with ProcessPoolExecutor(n) as pool:
            for i,_ in enumerate(pool.map(job,jobs),1):
                if i%8==0 or i==len(jobs):print(i,len(jobs),round(perf_counter()-start,1),flush=True)
        put(DEST/'clock.json',dict(workers=n,elapsed=perf_counter()-start,done=utc()))
    score()
if __name__=='__main__':start()
