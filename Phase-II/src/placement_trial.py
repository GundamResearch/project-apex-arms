"""U · How much can one ideal observation add? No ecological observations collected."""
from placement import *
from scipy.stats import beta
from scipy.special import expit
import time
ROOT_U=[62117643+4099*j for j in range(8)]
@lru_cache(maxsize=16)
def limits_binomial(n):
    k=np.arange(n+1)
    l=np.r_[0.,beta.ppf(.025,k[1:],n+1-k[1:])]
    h=np.r_[beta.ppf(.975,k[:-1]+1,n-k[:-1]),1.]
    return k,l,h
def off_interval(s,u,v,x):
    assert u*v<0.
    l=np.zeros_like(x);r=np.full_like(x,s)
    for _ in range(51):
        mid=(l+r)/2.
        z=shifted(mid,u)*shifted(s-mid,v)
        smaller=(z<x) if u>0 else (z>x)
        l=np.where(smaller,mid,l)
        r=np.where(smaller,r,mid)
    return (l+r)/2.
def uncertainty(b,i,g,s,u,v,truth,n,stage):
    """Exact expectation under repeated binomial tallies from the stated simulator."""
    k,ci0,ci1=limits_binomial(n)
    if stage=='reach':
        z=lambda t:np.exp(-t)
    else:
        z=lambda t:shifted(t,u)*shifted(s[i]-t,v)
    p=float(z(truth[i]))
    mass=binom.pmf(k,n,p)
    keep=mass>1.e-19
    mass=mass[keep];l=ci0[keep];h=ci1[keep]
    assert abs(mass.sum()-1.)<2.e-10
    if stage=='reach':
        lower=-np.log(h)
        upper=-np.log(np.maximum(l,1.e-300))
    else:
        a=off_interval(s[i],u,v,l);c=off_interval(s[i],u,v,h)
        lower=np.minimum(a,c);upper=np.maximum(a,c)
    true_low,true_high=sorted([z(b.lower[i]),z(b.upper[i])])
    ok=(l<=true_high)&(h>=true_low)
    # An interval incompatible with the posited model contributes no gain.
    lower=np.where(ok,lower,b.lower[i]);upper=np.where(ok,upper,b.upper[i])
    low=np.maximum(b.lower,lower[:,None]-b.D[:-1,i])
    high=np.minimum(b.upper,upper[:,None]+b.D[i,:-1])
    assert np.max(low-high)<5.e-10
    minimum=g.value(s,high);maximum=g.value(s,low)
    gmin,gmax=g.bounds(s,b);span=gmax-gmin
    coverage=mass@((l<=p)&(h>=p))
    expected=mass@(maximum-minimum)
    return dict(trials=n,method=stage,p0=p,coverage=coverage,no_intersection=mass@(~ok),initial=span,
         expected_width=expected,expected_gain=1.-expected/span,sign_fixed=mass@((minimum>0.)|(maximum<0.)))
def one_world(j,i,w,kind):
    a=Factorization(basis(w,designs()[kind]));_,stock,_,n=collect_shapes(a.m)
    ident=a.bounds('ordered')
    cells=[];draws=[];summary=[]
    ncase=len(GRID);grid=np.arange(ncase)
    fit=stock.reshape(ncase,-1)*a.reference[:a.n]
    most=np.argmax(fit,axis=1)
    xtrans=[a.mv([delta,0.,0.]) for delta in [-.30,+.30]]
    for family in ['ordered','label']:
        b=ident if family=='ordered' else a.bounds(family)
        for e in (0.,.05):
            fn,W,start,risk,best,ex=placement(a,b,stock,n,e)
            after=np.maximum(b.lower[None,:],a.t[best,None]-e-b.D[:-1,best].T)
            before=np.minimum(b.upper[None,:],a.t[best,None]+e+b.D[best,:-1])
            g0=fn(a.t);gmin=fn(b.upper);gmax=fn(b.lower)
            A,B=mass_tangent(a)[:2]
            def project(t):return g0+np.sum(W*(A*(np.exp(-a.t)-np.exp(-t))+B*(np.exp(a.t-a.s)-np.exp(t-a.s))),axis=1)
            min_post,max_post=project(before),project(after)
            assert np.min(g0-min_post)>-2.e-11 and np.min(max_post-g0)>-2.e-11
            assert np.max((max_post-min_post)-risk[grid,best])<1.e-10
            d0=(gmin<0.)&(gmax>0.);d1=(min_post<0.)&(max_post>0.)
            assert not np.any(d1 & ~d0)
            rows=pd.DataFrame(dict(block=j,world=i,spectrum=kind,family=family,error=e,f=GRID,span=start,ambiguous=d0,
                 best=best,prey_id=best//a.m.n,defence=a.grid[best%a.m.n],mass=a.masses[best//a.m.n]*M0,common=most,
                 guarantee=1.-risk[grid,best]/start,common_guarantee=1.-risk[grid,most]/start,random=1.-risk.mean(1)/start,
                 largest_weight=1.-risk[grid,W.argmax(1)]/start,observed_gain=1.-(max_post-min_post)/start,
                 rescued=d0 & ~d1,nominal=g0,post_min=min_post,post_max=max_post))
            rows['gain']=rows.guarantee-rows.common_guarantee
            summary.append(rows)
            focus=np.where(GRID==.735)[0][0]
            g=a.slope(stock[focus].ravel(),n[focus])
            site=best[focus]
            L,H=conditional(b,site,a.s,g,ex[focus,site],e)
            assert abs(H-L-risk[focus,site])<1.e-10
            if j==-1:
                for k in range(a.n):
                    cells.append(dict(spectrum=kind,family=family,error=e,f=.735,cell=k,share=fit[focus,k]/fit[focus].sum(),
                        mass=a.masses[k//a.m.n]*M0,prey_position=a.qgrid[k//a.m.n],defence=a.grid[k%a.m.n],worst=ex[focus,k],
                        guarantee=1.-risk[focus,k]/start[focus],chosen=int(site==k),common=int(most[focus]==k),t=a.t[k],s=a.s[k]))
            if not e and family=='ordered' and kind=='log':
                for number in (32,128,512,2048):
                    for label,which in [('reach',0),('smaller',0),('larger',1)]:
                        u,v,_=xtrans[which]
                        ans=uncertainty(b,site,g,a.s,u[0],v[0],a.t,number,label)
                        draws.append(dict(block=j,world=i,site=int(site),mass=a.masses[site//a.m.n]*M0,defence=a.grid[site%a.m.n],
                                          f=.735,nominal=g0[focus],originally_ambiguous=bool(d0[focus]),**ans))
    return pd.concat(summary,ignore_index=True),cells,draws
def batch(j):
    f=R/f'design_{j:02d}.csv.gz';g=R/f'tally_{j:02d}.csv';meta=f.with_suffix('.json')
    if f.exists() and g.exists() and meta.exists() and get(meta)['hash']==[sha(f),sha(g)]:return
    t=time.perf_counter()
    models=[BASELINE] if j<0 else envelope(3,ROOT_U[j])
    out=[one_world(j,i,w,kind) for i,w in enumerate(models) for kind in ('ends','log')]
    pd.concat([q for q,*_ in out],ignore_index=True).to_csv(f,index=False,compression={'method':'gzip','mtime':0})
    dump(g,[q for o in out for q in o[2]])
    if j==-1:dump(R/'map.csv',[q for o in out for q in o[1]])
    put(meta,dict(block=j,done=utc(),seconds=time.perf_counter()-t,hash=[sha(f),sha(g)]))
def summarize():
    p=pd.concat([pd.read_csv(R/f'design_{j:02d}.csv.gz') for j in range(len(ROOT_U))],ignore_index=True)
    t=pd.concat([pd.read_csv(R/f'tally_{j:02d}.csv') for j in range(len(ROOT_U))],ignore_index=True)
    a=p.groupby(['spectrum','family','error']).agg(n=('span','size'),span=('span','mean'),avg_best=('guarantee','mean'),
       avg_common=('common_guarantee','mean'),avg_uniform=('random','mean'),avg_weight=('largest_weight','mean'),benefit=('gain','mean'),
       identified_before=('ambiguous',lambda u:len(u)-int(u.sum())),ambiguous=('ambiguous','sum'),resolved=('rescued','sum'),
       empirical=('observed_gain','mean'))
    a['resolution']=a.resolved/a.ambiguous
    a.to_csv(R/'placement.csv')
    ts=t.groupby(['method','trials']).agg(n=('p0','size'),mean_gain=('expected_gain','mean'),min_coverage=('coverage','min'),incompatible=('no_intersection','mean'))
    ts.to_csv(R/'tallies.csv')
    assert t.coverage.min()>.95-1.e-9
    x=a.loc[('log','ordered',0.)];y=a.loc[('log','ordered',.05)];z=a.loc[('ends','ordered',0.)]
    decisions=dict(U1=bool(x.avg_best>.25 and x.benefit>.08),U2=bool(x.benefit>z.benefit+.05 and y.avg_best<x.avg_best-.08),
        U3=bool(ts.loc[('reach',512),'mean_gain']>max(ts.loc[(j,512),'mean_gain'] for j in ['smaller','larger'])+.05))
    put(R/'decisions.json',decisions)
    print(a.round(4).to_string());print(ts.round(4).to_string());print(decisions)
if __name__=='__main__':
    if 'pilot' in sys.argv:
        a,b,c=one_world(-1,0,BASELINE,'log')
        print(pd.DataFrame(c)[['method','trials','p0','coverage','expected_gain']].round(4).to_string(index=False))
    else:
        R.mkdir(exist_ok=True,parents=True)
        start=time.perf_counter()
        with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',3))) as pool:
            for j,_ in enumerate(pool.map(batch,range(-1,len(ROOT_U)))):print(j,perf_counter()-start,flush=True)
        put(R/'clock.json',dict(done=utc(),wall=time.perf_counter()-start))
        summarize()
