"""AC. Tissue-source thresholds under published regional mass allocations."""
from reconstruction import *
from identified import collect_shapes,GRID
from budget_trial import TIME_B,OBS_B,MEAS,choices
from lineages import make_seed
from concurrent.futures import ProcessPoolExecutor
from design import envelope
S_AC=566821493
W_AC=[178950527+2297*i for i in range(8)]
FRACTIONS=(0.,.25,.50,1.)
def params():
    yield -1,BASELINE
    for i,seed in enumerate(W_AC):
        for j,w in enumerate(envelope(2,seed)):
            yield 4*i+j,replace(w,tail=0.)
def specs():
    for i,name in enumerate(catalogue()):
        size=192 if name in ['Sellers','allo_Pref','Stan_min','Stan_max'] else 64
        for f in FRACTIONS:yield name,f,size
def model(a,name,t,f):
    return constructed(a,t,Budget(5/3,thigh=f,trunk=1.),name)
def directional(a,name,f,W,rate,hs,step=2.e-5):
    w=a.w
    y=np.zeros((2,3));y[:,2]=[-step,step]
    b=Budget(5/3,thigh=f,trunk=1.)
    v=full(w,name,y,b)
    U,V,E=response(w,*y.T,v)
    q=model(a,name,a.t,f)
    z=q.m.evaluate(y)
    def diff(p):return (p[1]-p[0])/(2.*step)
    mu,nu,alpha=diff(U),diff(V),diff(np.log(E))
    assert abs(nu)<1.e-13
    cost,H=diff(np.log(z[:,2*a.n])),diff(np.log(z[:,2*a.n+1]))
    c=W.sum(1)*alpha+rate*(hs*H-cost)
    b=a.bounds('local')
    order=[b.lower,b.upper,a.t]
    out=c[:,None]+(W@np.stack([-np.expm1(-t)*mu for t in order]).T)
    return out,np.array([mu,alpha,cost,H])
def rates(a,s,n):
    w=a.w
    stock=s.reshape(len(n),-1)
    T=stock@a.edible;B=1.+w.interference*n+T/a.cap0
    pay=stock*safe_ratio((n/B)[:,None]*a.reference[:a.n])
    R=pay@a.edible
    term=(1.-w.survival)*(R/(a.cost0*B))**w.selection
    rate=w.selection*term/(w.survival+term)
    W=rate[:,None]*a.edible*(pay/R[:,None]-stock/(a.cap0*B[:,None]))
    assert W.min()>-1.e-12
    return W,rate,T/(a.cap0*B)
def local(j,w):
    target=ROUT/f'grad_{j}.npz'
    if target.exists():return
    a=Factorization(basis(w,designs()['log']))
    cap,s,r,n=collect_shapes(a.m)
    v=rates(a,s,n)
    curves=[];slopes=[];check=[]
    for name in catalogue():
        p,g=directional(a,name,0.,*v)
        q,h=directional(a,name,1.,*v)
        m,k=directional(a,name,.5,*v)
        # Analytic dependence on source is linear at d=1 since every scaling
        # equals its reference value there. Verify at an interior fraction.
        check.append([abs(.5*(p+q)-m).max(),abs(.5*(g+h)-k).max()])
        curves.append([p,q]);slopes.append([g,h])
    assert np.max(check)<5.e-8
    with target.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,grad=curves,slopes=slopes,check=check)
    target.with_suffix('.tmp').replace(target)
def scan(item):return local(*item)
@lru_cache(maxsize=3)
def prepare(name,f):
    a=Factorization(basis(BASELINE,designs()['log']))
    qs=[model(a,name,t,f) for t in choices(a)]
    return qs,forcing(qs[0].m,.735,4480)
def path(i,r):return ROUT/f'state_{i:03d}_{r:04d}.npz'
def run(item):
    i,first,name,f=item
    fn=path(i,first)
    if fn.exists() and get(fn.with_suffix('.json'))['sha']==sha(fn):return
    start=perf_counter()
    all_q,seq=prepare(name,f)
    s=Scheme();q=all_q[0]
    y=[];metrics=[];meta=[]
    for r in range(first,first+16):
        key=lambda *k:make_seed(S_AC,r,*k)
        p=q.initial(100,key(0),replace(s,initial=0.,residual=0.))
        u=Patch(p.bodies,.78*seq[0,:,None]*q.m.m.src,p.additive,p.sex)
        pre=q.travel(u,seq[:1],[1],100,key(1),s)
        for j,model in enumerate(all_q):
            z=model.travel(pre.end,seq[1:],np.array(TIME_B)-1,100,key(2,i,j),s)
            y.append(z.obs[:,OBS_B]);meta.append([z.work+pre.work*int(j==0),z.cycles+int(j==0),z.extinct+1 if z.extinct>=0 else -1])
            metrics.append(z.end.bodies)
    out=np.stack(y).reshape(16,3,len(TIME_B),len(OBS_B));diag=np.array(meta).reshape(16,3,3)
    count=np.cumsum([0,*[len(x) for x in metrics]])
    v=full(BASELINE,name,np.concatenate(metrics),Budget(5/3,thigh=f,trunk=1.))
    values=np.column_stack([v[t] for t in ['extra_kg','thigh_factor','torso_factor','turn_rel','support_rel','bend_rel','yaw']])
    group=np.array([values[l:r].mean(0) if r>l else np.full(7,np.nan) for l,r in zip(count,count[1:])]).reshape(16,3,7)
    t=fn.with_suffix('.tmp')
    with t.open('wb') as h:np.savez_compressed(h,values=out,diagnostics=diag,biomechanics=group)
    t.replace(fn)
    put(fn.with_suffix('.json'),dict(sha=sha(fn),wall=perf_counter()-start,done=utc()))
def collect(i,n):
    r=[]
    for k in range(0,n,16):
        f=path(i,k)
        assert get(f.with_suffix('.json'))['sha']==sha(f)
        with np.load(f) as b:r.append([b[z] for z in ['values','diagnostics','biomechanics']])
    return [np.concatenate(y) for y in zip(*r)]
def summary():
    simulations=[];paired=[];index={};init=None;zvals={}
    for i,(name,f,n) in enumerate(specs()):
        v,d,aux=collect(i,n)
        np.testing.assert_array_equal(d[:,:,2]<0,v[:,:,-1,0]>0.)
        if init is None:init=v[:,:,0]
        np.testing.assert_allclose(v[:,:,0],init[:n],rtol=0.,atol=1.e-13)
        for j,arm in enumerate(['base','down','up']):
            m=v[:,j,-1];x=m[:,1];z=m[:,3];ok=m[:,0]>0
            zvals[name,f,arm]=z
            b=aux[:,j,:]
            r=dict(reference=name,thigh=f,index=i,n=n,arm=arm,N=m[:,0].mean(),present=int(ok.sum()),n_long=int((z>0.).sum()),
                 work=int(d[:,j,0].sum()),updates=int(d[:,j,1].sum()),z=np.nanmean(z),se_z=np.nanstd(z,ddof=1)/np.sqrt(ok.sum()),x=np.nanmean(x),
                 h=np.nanmean(m[:,2]),kg=M0*np.nanmean(m[:,MEAS.index('relative_kg')]),edge=np.nanmean(m[:,MEAS.index('edge')]),
                 log_leg_ratio=np.nanmean(z+BASELINE.distal*x),extra_kg=np.nanmean(b[:,0]),thigh_factor=np.nanmean(b[:,1]),
                 trunk_factor=np.nanmean(b[:,2]),turn=np.nanmean(b[:,3]),support=np.nanmean(b[:,4]),stress=np.nanmean(b[:,5]),yaw=np.nanmean(b[:,6]))
            simulations.append(r);index[name,f,arm]=r
    for name in catalogue():
        for arm in ['base','down','up']:
            d=zvals[name,0.,arm]-zvals[name,1.,arm]
            n=np.isfinite(d).sum()
            paired.append(dict(reference=name,arm=arm,joint=n,gap=np.nanmean(d),se=np.nanstd(d,ddof=1)/np.sqrt(n),
                z0=index[name,0.,arm]['z'],z1=index[name,1.,arm]['z'],zhalf=index[name,.50,arm]['z']))
    q=pd.DataFrame(simulations);pairs=pd.DataFrame(paired)
    q.to_csv(ROUT/'simulation.csv',index=False);pairs.to_csv(ROUT/'paired.csv',index=False)
    rows=[];sensitivity=[];error=0.
    for j,w in params():
        d=np.load(ROUT/f'grad_{j}.npz')
        error=max(error,float(d['check'].max()))
        for k,name in enumerate(catalogue()):
            p,r=d['grad'][k];u,v=d['slopes'][k]
            sensitivity.append(dict(world=j,reference=name,u0=u[0],u1=v[0],search=u[1],cost0=u[2],cost1=v[2],capacity0=u[3],capacity1=v[3]))
            for a,f in enumerate(GRID):
                start,stop=p[a],r[a]
                diff=start-stop
                roots=np.divide(start,diff,out=np.full_like(start,np.nan),where=abs(diff)>1.e-12)
                good=bool((diff>0.).all())
                exact=bool(good and (roots>0.).all() and (roots<1.).all())
                h=(start+stop)*.5
                rows.append(dict(world=j,reference=name,f=f,falling=int(good),inside=int(exact),base_alpha=roots[2],
                    alpha_min=min(roots[:2]) if good else np.nan,alpha_max=max(roots[:2]) if good else np.nan,
                    base_trunk=start[2],base_thigh=stop[2],base_half=h[2],lo_trunk=min(start[:2]),hi_trunk=max(start[:2]),
                    lo_thigh=min(stop[:2]),hi_thigh=max(stop[:2]),lo_half=min(h[:2]),hi_half=max(h[:2])))
    z=pd.DataFrame(rows)
    z.to_csv(ROUT/'funding.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    dump(ROUT/'properties.csv',sensitivity)
    a=z[(z.world==-1)&(z.f==.735)].set_index('reference')
    a.to_csv(ROUT/'anchor.csv')
    t=z[z.world>=0].groupby('reference').agg(n=('f','size'),decreasing=('falling','sum'),inside=('inside','sum'),
        median=('base_alpha','median'),all_pos_half=('lo_half',lambda x:sum(x>0)),all_neg_half=('hi_half',lambda x:sum(x<0)))
    t.to_csv(ROUT/'robust.csv')
    main=pairs[~pairs.reference.str.contains('_met')].copy()
    z1=z[z.world>=0].pivot(index=['world','f'],columns='reference',values='base_half')
    out=dict(AC1=bool(a.base_alpha.max()-a.base_alpha.min()>.4 and a.loc['Stan_min'].base_alpha>a.loc['Sellers'].base_alpha),
        AC2=bool((main.gap>0).mean()>.90),AC3=bool(index['Sellers',.5,'base']['z']<0<index['allo_Pref',.5,'base']['z']),
        AC4=bool(((z1['Sellers']<0)&(z1['allo_Pref']>0)).mean()>.15),source_spread=float(a.base_alpha.max()-a.base_alpha.min()),
        sign_pairs=int(((z1['Sellers']<0)&(z1['allo_Pref']>0)).sum()),n_pairs=len(z1),max_linearity=error,
        work=int(q.work.sum()),updates=int(q.updates.sum()),branches=int(q.n.sum()),starts=192,
        first_repeats=int(q.n.sum()//3-192))
    put(ROUT/'decisions.json',out)
    print(a[['base_alpha','alpha_min','alpha_max','base_half']].round(4))
    print(pairs[pairs.arm=='base'].round(4).to_string(index=False))
    print(out)
def main():
    ROUT.mkdir(exist_ok=True)
    if 'check' not in sys.argv:
        save();start=perf_counter();nj=int(os.getenv('APEX_JOBS',10))
        jobs=[(i,r,n,f) for i,(n,f,size) in enumerate(specs()) for r in range(0,size,16)]
        put(ROUT/'plan.json',dict(cases=list(specs()),seed=S_AC,world_seeds=W_AC,arms=['base','down','up'],times=TIME_B,variables=MEAS,
            diag=['work','updates','loss'],biology=['extra_kg','thigh_factor','torso_factor','turn_rel','support_rel','bend_rel','yaw'],
            grid=GRID.tolist(),templates=list(catalogue())))
        with ProcessPoolExecutor(nj) as pool:
            list(pool.map(scan,params()))
            print('gradient done',perf_counter()-start,flush=True)
            for k,_ in enumerate(pool.map(run,jobs),1):
                if k%8==0 or k==len(jobs):print(k,len(jobs),round(perf_counter()-start,2),flush=True)
        put(ROUT/'clock.json',dict(wall=perf_counter()-start,workers=nj,done=utc()))
    summary()
if __name__=='__main__':main()