"""AR. Independent conditional extinction clock estimates and finite-population test."""
from three_types import *
from math import exp,log,expm1
from scipy.stats import binom
DIR=OUT/'delay'
SEED_AR=336731504
QUANT=(.10,.25,.50,.75,.90)
SCAN=[1000,3000,10000,30000,50000,75000,100000,150000,250000,500000]
@lru_cache(maxsize=1)
def timer():
    a=compiled('delay',['draws.h','delay.c'],False)
    a.clock_run.argtypes=[C.c_void_p]*3+[C.c_int,C.c_uint64,C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_void_p]
    a.clock_run.restype=C.c_int
    return a
def runclock(par,tab,x,scale,seed,times):
    assert len(x)==19 and len(par)==96 and tab.shape==(3,34)
    obs=np.array(times,dtype=np.int32)
    assert np.all(np.diff(obs)>0) and obs[0]>=0
    y=np.full((len(obs),22),np.nan);diag=np.zeros(10)
    p,q,r=arr(par),arr(tab),arr(x)
    z=timer().clock_run(p.ctypes.data,q.ctypes.data,r.ctypes.data,scale,seed,obs.ctypes.data,len(obs),int(obs[-1]),y.ctypes.data,diag.ctypes.data)
    if z!=len(times) or not np.isfinite(y).all():raise RuntimeError(('clock',z))
    return y,diag
def decay(s,ns):
    r=exp(s);u=1.;vals=[]
    for j in range(1,int(ns[-1])+1):
        u=-expm1(-r*u)
        if j==ns[len(vals)]:vals.append(u*exp(-j*s))
    return np.array(vals)
def clockq(s,cc,k,p=.5):
    return (log(k*cc)-log(-log(p)))/(-s) if s<0. and cc>0. else np.nan
def const_quantiles(s,N):
    """Exact frozen Poisson branching quantiles, valid even outside asymptotic window."""
    r=exp(s);u=1.;step=0;values=[]
    targets=[-expm1(log(p)/int(round(N))) for p in QUANT]
    for target in targets:
        while u>target and step<25000000:
            u=-expm1(-r*u)
            step+=1
        values.append(step if u<=target else np.nan)
    return values
def init():
    a=spec();z,y,cap=anchor(a)
    par=setup(a,cap);H=HS[1]
    for t in [.025,.05,.1]:
        tab=spread(a,H,[-t,0.,t])
        co,s,sr=one_pair(a,y,cap,t,H)
        n=co[:2].sum();pi=co[1]/n
        eq=np.insert(co,1,0.)
        rad=max(abs(np.linalg.eigvals(eco_jac(a,eq,tab,cap))))
        assert sr<1 and s<0 and rad<1 and abs(rad-max(sr,exp(s)))<1.e-10
        for k,x in [('three',weights3(y[0],[.25,.50,.25],y[1:])),('return',weights3(n,[(1.-pi)*.99,.01,.99*pi],co[2:]))]:
            yield t,k,x,par,tab,(s,sr,rad,eq,-(z['high_left']+z['high_right'])*t*t/4.)
def plan():
    oi=[];counts=[];audit=[]
    for t,k,x,par,tab,diag in init():
        s,sr,rad,eq,s2=diag
        ns=np.rint(np.array([16.,19.,22.])/(-s)).astype(int)
        c=decay(s,ns.tolist())
        times=np.r_[0,1,50,ns]
        y,r=runclock(par,tab,x,0,0,times)
        q,u=start(par,tab,x,0,0,ns[-1],times)
        assert np.array_equal(y,q) and np.array_equal(u,r[:8])
        b=y[-3:,1]*np.exp(-ns*s)
        s1=log(y[1,20])
        err=max(abs(y[-1,:19]-eq))
        assert abs(b[-1]/b[-2]-1)<2.e-6 and abs(c[-1]/c[-2]-1)<2.e-6 and err<1.e-7
        rec=dict(t=t,kind=k,lim_log=s,lim_r=exp(s),pair_radius=sr,radius=rad,quadratic=s2,relative_error=s2/s-1.,
                 start_log=s1,begin=float(x[1]),C=b[-1],c=c[-1],eps_C=b[-1]/b[-2]-1.,eps_c=c[-1]/c[-2]-1.,
                 delay=log(10.)/(-s),steps=ns[-1],eq_err=err)
        oi.append(rec)
        mul=4 if t==.025 else 1
        for scale in [1000000*mul,10000000*mul]:
            if t==.025 and k=='return':continue
            n=256 if k=='return' or t==.025 else 512
            horizon=int(round(1000./(t*t)))
            founders=allocation(scale,x[:3].sum())[1] if k=='three' else x[1]*scale
            for p,const in zip(QUANT,const_quantiles(s1,founders)):
                when=clockq(s,b[-1]*c[-1],scale,p)
                if when>horizon:raise ValueError(horizon)
                counts.append(dict(t=t,kind=k,scale=scale,p=p,n=n,end=horizon,reference=when,
                     check=max(0,int(np.rint(when))),without_c=clockq(s,b[-1],scale,p),
                     deterministic_tail=log(scale*b[-1])/(-s),initial_branch=const,initial_density=log(x[1]*scale)/(-s1) if s1<0 else np.nan))
        if t==.05 and k=='three':
            for kk in [1000,30000,10000000]:
                for seed in [3401,4802,39003]:
                    times=np.arange(0,32001,1000)
                    w,v=runclock(par,tab,x,kk,seed,times)
                    old,m=start(par,tab,x,kk,seed,times[-1],times)
                    assert np.array_equal(w[:len(old)],old) and np.array_equal(m[:2],v[:2])
                    audit.append(dict(t=t,kind=k,scale=kk,seed=seed,prefix_steps=m[2],samples=len(old),maximum=max(abs(w[:len(old)]-old).ravel())))
    pd.DataFrame(oi).to_csv(DIR/'constants.csv',index=False)
    pd.DataFrame(counts).to_csv(DIR/'prediction.csv',index=False)
    dump(DIR/'control.csv',audit)
    print(pd.DataFrame(oi).to_string(index=False))
    print(pd.DataFrame(counts).query('p==.5').to_string(index=False))
def configuration():
    lookup={(t,k):(x,p,b) for t,k,x,p,b,_ in init()}
    pred=pd.read_csv(DIR/'prediction.csv')
    tests=[]
    for r in pred[pred.p==.5].itertuples():
        tests.append((r.t,r.kind,r.scale,r.n,r.end))
    for kk in SCAN:tests.append((.05,'three',kk,384,160000))
    for id,(t,k,kk,n,end) in enumerate(tests):
        x,par,tab=lookup[t,k]
        if k=='three':x=np.r_[allocation(kk,x[:3].sum())/float(kk),x[3:]]
        every=int(end//40)
        times=np.arange(0,end+1,every)
        assert times[-1]==end
        for j in range(0,n,8):yield id,t,k,kk,x,par,tab,j,times
def simulate(args):
    id,t,k,kk,x,par,tab,j,times=args
    rec=[];path=[]
    for rep in range(j,j+8):
        seed=make_seed(SEED_AR,id,rep)
        y,m=runclock(par,tab,x,kk,seed,times)
        first,dead,end,mask,work,L,M,R,mid,flank=map(int,m)
        assert end==times[-1] and (mid>0)==(M==0) and (flank>0)==(L*R==0)
        assert first==min([i for i in (mid,flank) if i] or [0])
        rec.append(dict(case=id,t=t,kind=k,scale=kk,rep=rep,seed=seed,steps=end,mask=mask,work=work,
                   left=L,mid=M,right=R,middle_time=mid,flank_time=flank,flank_first=int(flank>0 and (mid==0 or flank<mid)),
                   tie=int(mid>0 and flank==mid),censored=int(mid==0),first=first))
        u=np.rint(y[:,:3]*kk).astype(np.int32)
        assert ((u[:,1]==0)==((mid>0)&(times>=mid))).all()
        path.append(u)
    return rec,np.stack(path),times
def runs():
    import itertools
    timer();jobs=list(configuration())
    start0=perf_counter();workers=int(os.getenv('APEX_JOBS',4))
    path=Path(os.environ.get('APEX_WORK',OUT/'build'))/('ar_'+sha(DIR/'prediction.csv')[:8]+'_'+sha(__file__)[:8])
    path.mkdir(exist_ok=True,parents=True)
    def work(i):
        f=path/f'{i:04d}.npz'
        if f.exists():return 0
        data,v,t=simulate(jobs[i])
        out=f.with_suffix('.tmp.npz')
        np.savez_compressed(out,records=json.dumps(data),v=v,t=t)
        out.replace(f)
        return sum(r['steps'] for r in data)
    elapsed0=0;updates=0
    with ThreadPoolExecutor(workers) as pool:
        for i,count in enumerate(pool.map(work,range(len(jobs))),1):
            updates+=count
            if i%16==0 or i==len(jobs):
                print(i,len(jobs),updates,round(perf_counter()-start0,1),flush=True)
    grouped=[];seen=set();cases={}
    for i,job in enumerate(jobs):
        with np.load(path/f'{i:04d}.npz') as d:
            rec=json.loads(str(d['records']));grouped.extend(rec)
            cases.setdefault(job[0],[]).append(d['v'])
            cases[f't{job[0]}']=d['t']
    sample=pd.DataFrame(grouped)
    assert len(sample)==sample.seed.nunique()==8*len(jobs)
    sample.to_csv(DIR/'chains.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    np.savez_compressed(DIR/'paths.npz',**{str(u):np.concatenate(v) if isinstance(v,list) else v for u,v in cases.items()})
    put(DIR/'work.json',dict(workers=workers,chains=len(sample),updates=int(sample.steps.sum()),type_updates=int(sample.work.sum()),
          new_updates=updates,elapsed=perf_counter()-start0,blocks=len(jobs),run_seed=SEED_AR))
if __name__=='__main__':
    DIR.mkdir(exist_ok=True)
    if 'plan' in sys.argv:plan()
    elif 'runs' in sys.argv:runs()
    else:raise SystemExit('Choose plan then runs.')
