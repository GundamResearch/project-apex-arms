"""BL4. Exact order-statistic guardrails and quadrature for an even IID sample."""
from mixture_tail import *
from scipy.stats import binom
from scipy.special import xlogy
from scipy.integrate import quad
def density(m,x):
    mass=m.level(x);z=(mass-m.mu)/m.sd
    jac=mass/(.362*x)
    u=annual(mass[1],'Reptile')
    q=np.exp(np.log(.001/u[:,None])*m.frac)
    gain=(1.-q+q*m.frac)@m.xy
    jac[1]=mass[1]/(.362*u*gain)
    return np.exp(-.5*z*z)/(np.sqrt(2*np.pi)*m.sd*(1-m.drop))*jac@m.w
def iid(m,x,n=1000000):
    k=n//2
    d=m.half(x)
    val=.5+d
    left=betainc(k,k+1.,val)
    right=betainc(k+1.,k,val)
    # Every observation vector has k or fewer on one side. The only unresolved
    # case has exactly k on each side. With location x chosen as the divider,
    # the maximum of k truncated draws has CDF (F(y)/F(x))**k.
    split=binom.pmf(k,n,val)
    assert abs(left-right-split)<3.e-10
    def integrand(y):
        z=2.*x-y
        # P(max_left in dy and min_right > 2x-y | k on each side)
        dl,dr=m.half(y),m.half(z)
        ratio=(k-1)*np.log1p((dl-d)/val)+k*np.log1p((d-dr)/(1.-val))
        return k*density(m,y).mean()/val*np.exp(ratio)
    if split<1.e-14:return dict(middle=left,lower=right,upper=left,split=split,only=0.,qerr=split,rem=0.)
    rem=split*np.exp(k*np.log((.5+m.half(LEVEL))/val))
    # Allow for a boundary layer as narrow as 1/n.
    pt=[x-r for r in [10.,6.,3.,1.25,.5,.25,.125,.0625,.025,.01,.002,.0005,.0001,2.e-5,4.e-6] if LEVEL<x-r<x]
    prob,e=quad(integrand,LEVEL,x,epsabs=2.e-10,epsrel=5.e-9,points=sorted(pt),limit=150)
    assert 0<=prob<=1.+2.e-8 and e<1.e-7
    y=left-split*prob
    assert right-2.e-10<=y<=left+1e-12
    return dict(middle=y,lower=right,upper=left,split=split,only=1.-prob,qerr=e*split,rem=rem)
def sides(x,n,tol=1.e-13):
    # Distribution of the combined misclassification count on each side.
    # Restrict to a very small known omission probability.
    arrays=[];starts=0;drops=0.
    for p in x:
        l,h=int(binom.ppf(tol,n,p)),int(binom.isf(tol,n,p))
        starts+=l;arrays.append(binom.pmf(np.arange(l,h+1),n,p))
        drops+=binom.cdf(l-1,n,p)+binom.sf(h,n,p)
    y=np.convolve(*arrays)
    assert abs(y.sum()-1)<2.e-9
    return y,starts,drops
def fixed(m,x,n=1000000):
    assert n%4==0
    u,v=m.components(x)
    a,i,a0=sides(u[:2],n//4)
    b,j,b0=sides(v[2:],n//4)
    w=np.convolve(a,b[::-1])
    result=np.arange(w.size)+i-j-(b.size-1)
    return dict(fixed_lower=w[result>0].sum(),fixed_upper=w[result>=0].sum(),omit=a0+b0)
def logistic_shift(m,wt):
    def q(x):
        low,high=m.components(x)
        return (wt-.5)+(1.-wt)*.5*sum(low[:2])-wt*.5*sum(high[2:])
    return brentq(q,LEVEL,90.)
def run():
    assert list(MODE[:4])==['step','hyperbolic','linear','Weibull']
    D4.mkdir(parents=True,exist_ok=True)
    points=[];rows=[];target=[];design=[];audit=[]
    t=perf_counter()
    for style in ['round','ceil','floor']:
        for bits in (15,18):
            m=Mixed(style,bits)
            median=m.quant(.5)
            values=[]
            for y in (32.9981,median,median+1.,38.45,38.50,38.55,44.):
                d=m.half(y)
                a=dict(style=style,bits=bits,threshold=y,centered_cdf=d,
                    cdf=.5+d,density=density(m,y).mean(),**fixed(m,y))
                if bits==15 and style=='round':
                    a.update(iid(m,y))
                    values.append(a)
                points.append(a)
            lo,hi=interval(m,1_000_000)
            if bits==15:
                for e in (.1,.25,.50,1.,2.):
                    dminus=-m.half(median-e);dplus=m.half(median+e)
                    d=min(dplus,dminus)
                    # Hoeffding upper bound on the probability of missing EITHER endpoint.
                    sufficient=int(math.ceil(np.log(40.)/(2.*d*d)))
                    m0=max(1.,(.5*norm.ppf(.975)/d)**2)
                    guess=brentq(lambda v:norm.sf(2*dminus*np.sqrt(v))+norm.sf(2*dplus*np.sqrt(v))-.05,m0*.00001,m0*3.,xtol=1.e-6)
                    target.append(dict(style=style,half_window=e,dminus=dminus,dplus=dplus,log10_bound=np.log10(float(sufficient)),sufficient=sufficient,normal_n=guess))
                for wt in (.49,.495,.499,.4999,.49999,.5,.50001,.5001,.501,.505,.51):
                    design.append(dict(style=style,wt_low=wt,median=logistic_shift(m,wt)))
            rec=dict(style=style,bits=bits,median=median,lo=lo,hi=hi,
                     older=hyp if (hyp:=m.half(38.5)) else 0.,rate=density(m,median).mean(),ceiling=m.ceiling)
            if bits==15 and style=='round':
                loc=[r for r in values if 38.4<r['threshold']<38.6]
                rec.update(rounded38=loc[2]['middle']-loc[0]['middle'],error=max(r['qerr']+r['rem'] for r in loc),
                           expect_gap=(loc[2]['cdf']-loc[0]['cdf'])*1000000)
            rows.append(rec)
            if bits==15:audit.append(m.audit()|dict(rounding=style))
            print(style,bits,rec,flush=True)
    m=Mixed()
    x=samples()
    # Recreate the BL3 draw vector. Optionally use the separately validated CPU path.
    if os.environ.get('APEX_LIFE_CPU','0')=='1':
        from life_cpu import evaluate_cpu
        y=evaluate_cpu(x,28,0,4,'width')
    else:
        from device_log import cp
        y=evaluate(cp.asarray(x),28,0,4,'width')
    v=y[:,4]
    assert 32.99<np.median(v)<33.01
    trace=[]
    for j in np.arange(29.,71.001,.05):
        l,h=m.components(j)
        density_j=density(m,j)
        dq=(m.half(j+.0001)-m.half(j))/.0001
        assert abs(density_j.mean()-dq)<4.e-6
        a=dict(age=j,empirical=float((v<=j).mean()),cdf=.5+m.half(j),density=density_j.mean())
        a.update({k+'_cdf':w for k,w in zip(MODE[:4],l)})
        a.update({k+'_pdf':w for k,w in zip(MODE[:4],density_j)})
        trace.append(a)
    series=pd.DataFrame(trace)
    check=dict(maximum=float(abs(series.empirical-series.cdf).max()),precision=audit,measured=float(np.median(v)),elapsed=perf_counter()-t)
    put(D4/'validation.json',check)
    for key,u in [('distribution',trace),('levels',points),('quantile',rows),('resolution',target),('design',design)]:
        pd.DataFrame(u).to_csv(D4/(key+'.csv'),index=False)
    print(check)
if __name__=='__main__':run()
