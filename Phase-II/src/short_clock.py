"""AW. Finite-time correction. Separate discovery and validation cases."""
from delay import *
from delay_score import order_at
AW=OUT/'short_clock'
SEED_AW=410306897
METHODS=('late','finite','initial')
def estimate(s,C,c,K,p):
    t=np.log1p(c*(K*C/(-log(p))-1.))/(-s)
    return max(0,int(np.rint(t)))
def prepare_aw():
    a=spec();z,y,cap=anchor(a)
    par=setup(a,cap);H=HS[1]
    for t in [.035,.075]:
        tab=spread(a,H,[-t,0.,t]);co,s,sr=one_pair(a,y,cap,t,H)
        n=co[:2].sum();pi=co[1]/n
        eq=np.insert(co,1,0.)
        rad=max(abs(np.linalg.eigvals(eco_jac(a,eq,tab,cap))))
        assert sr<1 and s<0 and rad<1 and abs(rad-max(sr,exp(s)))<1.e-10
        for m in [.001,.01,.05]:
            x=weights3(n,[(1.-pi)*(1.-m),m,pi*(1.-m)],co[2:])
            yield t,m,x,par,tab,s,sr,eq
def validate_recurrence(r,s,c,times):
    q=1.;score=[];now=0
    for h in sorted(set(times)):
        while now<h:
            q=-expm1(-r*q)
            now+=1
        den=1.-(1.-c)*exp(s*h)
        approx=c*exp(s*h)/den
        bound=-log(1.-r)*c/(6.*den)
        err=abs(approx/q-1.)
        assert err<bound+1.e-7
        score.append(dict(r=r,at=h,scalar=q,finite=approx,rel=err,bound=bound))
    return score
def plan_aw():
    cfg=[];score=[];params=[];key=0
    for t,m,x,par,tab,s,sr,eq in prepare_aw():
        ns=np.rint(np.array([18.,21.,24.])/(-s)).astype(int)
        c=decay(s,ns.tolist())
        w,diag=runclock(par,tab,x,0,0,np.r_[0,1,ns])
        b=w[-3:,1]*np.exp(-ns*s)
        assert abs(b[-1]/b[-2]-1)<2.e-7 and abs(c[-1]/c[-2]-1)<2.e-7 and max(abs(w[-1,:19]-eq))<1.e-8
        s1=log(w[1,20]);assert s1<0.
        C=b[-1];c=c[-1]
        params.append(dict(t=t,fraction=m,first_log=s1,asymptotic_log=s,C=C,c=c,initial=x[1],radius=sr,steps=ns[-1]))
        for kk in [100000,1000000,10000000]:
            const=const_quantiles(s1,kk*x[1])
            cases=[]
            for p,q in zip(QUANT,const):
                cases.append(dict(case=key,t=t,fraction=m,scale=kk,p=p,n=384,
                    finite=estimate(s,C,c,kk,p),late=max(0,int(np.rint(clockq(s,C*c,kk,p)))),initial=q))
            end=max(row[col] for row in cases for col in METHODS)
            for r in cases:r['steps']=int(end+np.ceil(.5/(-s)))
            key+=1;cfg.extend(cases)
        score.extend(validate_recurrence(exp(s),s,c,[r['finite'] for r in cfg if r['t']==t and r['fraction']==m]))
    dump(AW/'constants.csv',params)
    dump(AW/'prediction.csv',cfg)
    dump(AW/'recurrence.csv',score)
    print(pd.DataFrame(cfg).query('p==.5').to_string(index=False))
def draws(args):
    q,x,par,tab,first=args
    rows=[]
    for i in range(first,first+12):
        seed=make_seed(SEED_AW,int(q['case']),i)
        u,d=runclock(par,tab,x,int(q['scale']),seed,[int(q['steps'])])
        event,flags,steps,mask,work,L,M,R,mid,flank=map(int,d)
        assert (mid>0)==(M==0) and (flank>0)==(L*R==0)
        rows.append(dict(case=q['case'],rep=i,seed=seed,steps=steps,work=work,mid=mid,flank=flank,flank_first=int(0<flank and (mid==0 or flank<mid)),
                 left=L,center=M,right=R))
    return rows
def simulate_aw():
    cfg=readcsv(AW/'prediction.csv')
    lookup={(t,m):(x,par,tab) for t,m,x,par,tab,*_ in prepare_aw()}
    tasks=[(r,*lookup[float(r['t']),float(r['fraction'])],first) for r in cfg if float(r['p'])==.5 for first in range(0,int(r['n']),12)]
    jobs=int(os.getenv('APEX_JOBS',4));timer()
    start0=perf_counter()
    tdir=Path(os.environ.get('APEX_WORK',OUT/'build'))/('aw_'+sha(__file__)[:9]+'_'+sha(AW/'prediction.csv')[:9])
    def worker(i):
        p=tdir/f'{i:04d}.csv'
        if not p.exists():dump(p,draws(tasks[i]))
        return readcsv(p)
    runs=[]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for i,v in enumerate(pool.map(worker,range(len(tasks))),1):
            runs.extend(v)
            if i%24==0:print(i,len(tasks),round(perf_counter()-start0,2),flush=True)
    v=pd.DataFrame(runs)
    assert v.seed.nunique()==len(v)==18*384
    v.to_csv(AW/'finite.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    put(AW/'work.json',dict(elapsed=perf_counter()-start0,workers=jobs,seed=SEED_AW,replicates=len(v),
        updates=int(v.steps.astype(np.int64).sum()),type_updates=int(v.work.astype(np.int64).sum())))
def measure(q,x):
    obs,lo,hi=order_at(x,q.p)
    rec=dict(observed=obs,lo=lo,hi=hi)
    for name in METHODS:
        u=getattr(q,name)
        p=np.mean((x>0)&(x<=u)) if u<=q.steps else np.nan
        rec.update({name:u,name+'_rate':p,name+'_error':abs(p-q.p)})
    return rec
def score_aw():
    u=pd.read_csv(AW/'finite.csv.gz',dtype={'seed':str})
    v=pd.read_csv(AW/'prediction.csv')
    rows=[];pilot=[]
    for q in v.itertuples():
        r=u[u.case==q.case];assert len(r)==q.n
        rows.append(dict(case=q.case,t=q.t,fraction=q.fraction,scale=q.scale,p=q.p,n=q.n,steps=q.steps,flank_first=int(r.flank_first.sum()),
            censored=int((r.mid==0).sum()),**measure(q,r.mid.values)))
    p=pd.read_csv(DIR/'prediction.csv')
    d=pd.read_csv(DIR/'constants.csv').set_index(['t','kind'])
    e=pd.read_csv(DIR/'chains.csv.gz',dtype={'seed':str})
    p['steps']=p.end;p['late']=p.check;p['initial']=p.initial_branch
    p['finite']=[estimate(d.loc[(k.t,k.kind),'lim_log'],d.loc[(k.t,k.kind),'C'],d.loc[(k.t,k.kind),'c'],k.scale,k.p) for k in p.itertuples()]
    for q in p.itertuples():
        r=e[(e.t==q.t)&(e.kind==q.kind)&(e.scale==q.scale)];assert len(r)==q.n
        pilot.append(dict(t=q.t,kind=q.kind,scale=q.scale,p=q.p,n=q.n,**measure(q,r.middle_time.values)))
    dump(AW/'evaluation.csv',rows);dump(AW/'pilot.csv',pilot)
    a=pd.DataFrame(rows)
    b=a[(a.scale>=1.e6)&(a.fraction<=.01)]
    assert len(b)==40
    ec=[tag+'_error' for tag in METHODS]
    med=a[a.p==.5]
    sm=dict(primary=b[ec].mean().to_dict(),all_mean=a[ec].mean().to_dict(),all_median=a[ec].median().to_dict(),
        cases=len(med),first_loss=int(med.flank_first.sum()),censored=int(med.censored.sum()),unscored=int(a[ec].isna().sum().sum()),
        max_scalar_error=float(pd.read_csv(AW/'recurrence.csv').rel.max()))
    sm['AW1']=bool(sm['primary']['finite_error']<.05 and sm['primary']['finite_error']<=.5*sm['primary']['late_error'])
    put(AW/'status.json',sm)
    print(sm)
    print(med[['t','fraction','scale','observed','finite','late','initial','finite_rate','flank_first','censored']].to_string(index=False))
if __name__=='__main__':
    AW.mkdir(exist_ok=True)
    if 'plan' in sys.argv:plan_aw()
    else:
        if 'score' not in sys.argv:simulate_aw()
        score_aw()
