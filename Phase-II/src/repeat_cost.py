"""AE. Hard budget, stopping, censoring and finite-panel noise.
Two independent computation routes. All settings are artificial.
"""
from repeated import *
SEED=183186239
BUDGETS=(150,600,2400,9600,38400)
REPS=4096
def settings():
    yield 'point',np.array([[1.,.6,.72]])
    yield 'rare',np.array([[.91,.0007,.96],[.09,.65,.45]])
    yield 'ceiling',np.array([[1.,.99,.99]])
    yield 'dependence',np.array([[.62,.18,.91],[.28,.85,.08],[.10,.8,.84]])
    for n,interior in [(2,False),(2,True),(5,True)]:
        a,b=law(n,interior)
        for k,z in zip(('a','b'),(a,b)):yield f'pair_{n}_{int(interior)}_{k}',z
def plans(L):
    return L//3,int(np.ceil(np.sqrt(L)))
def bound(L,u=1.,v=1.):
    N,m=plans(L)
    t=L-2*N
    overflow=np.exp(-t*t/(2*N*m+(2./3.)*m*t))
    bias=.5*v*(m/(m+1.))**m/(m+1.)
    mse=bias*bias+(u+v)**2/(4*N)+max(u,v)**2*overflow
    return overflow,bias,mse
def categories(mix,m,u=1.,v=1.):
    w,p,q=mix.T
    base=w*p*q
    x=np.arange(1,m+1)
    # On the first repeat passing, the second-stage outcome has
    # success probability q. Earlier failed approaches require no q draws.
    joint=base[:,None]*p[:,None]*(1.-p[:,None])**(x[None,:]-1)
    censor=float(base@((1-p)**m))
    prob=np.r_[1.-base.sum(),q@joint,(1.-q)@joint,censor]
    if np.min(prob)<-1.e-14:raise ValueError
    prob=np.clip(prob,0,1)
    cost=np.r_[0,x,x,m]
    score=np.r_[0.,-u*(x>1),-u*(x>1)+v,-u+.5*v]
    np.testing.assert_allclose(prob.sum(),1.,atol=2.e-14)
    assert abs(prob@cost-w@(q*(1.-(1.-p)**m)))<3.e-14
    assert abs(prob@score-D(mix,u,v))<=censor*v/2+5.e-14
    # Put the largest cell last to avoid roundoff at a tiny final tail.
    return prob[::-1],cost[::-1],score[::-1]
def check_draws(rng,mix,n=200_000,m=23):
    # Actual successive draws until the first repeated pass or truncation.
    w,p,q=mix.T
    j=rng.choice(len(w),n,p=w)
    a=(rng.random(n)<p[j])&(rng.random(n)<q[j])
    alive=np.flatnonzero(a)
    first=np.zeros(n)
    score=np.zeros(n)
    cost=np.zeros(n)
    for k in range(m):
        passed=rng.random(len(alive))<p[j[alive]]
        cost[alive]+=1
        ok=alive[passed]
        if not k:first[ok]=1
        b=rng.random(len(ok))<q[j[ok]]
        score[ok]=first[ok]-b
        alive=alive[~passed]
    score[alive]=-.5
    weights,c,s=categories(mix,m)
    def audit(actual,target):
        v=weights@target
        sd=np.sqrt(weights@(target-v)**2/n)
        assert abs(actual-v)<7*sd+1.e-6
        return actual,v,(actual-v)/sd if sd>0 else 0.
    return dict(n=n,cap=m,cost=int(cost.sum()+n),censored=len(alive),
        **dict(zip(['score','expected','score_z'],audit(score.mean(),s))),
        **dict(zip(['retry_cost','expected_retry_cost','cost_z'],audit(cost.mean(),c))))
def panel_coeff(mix,n):
    _,a=panel(n,*mix[:,1:].T)
    _,k=coefficient(n)
    p=a@mix[:,0]
    mean=p@k
    return float(mean),float(p@((k-mean)**2))
def compare():
    R.mkdir(exist_ok=True)
    rng=np.random.default_rng(SEED)
    records=[];values=[];scores=[];draws=[]
    for name,mix in settings():
        draws.append(dict(case=name,**check_draws(rng,mix)))
        w,p,q=mix.T
        value=D(mix)
        P,Z,_,_=moments(mix)
        full=1+w@(q*(p>0))
        assert full<=2.-P+Z+1.e-14
        for L in BUDGETS:
            N,m=plans(L)
            upper,bias,mse=bound(L)
            prob,c,s=categories(mix,m)
            counts=rng.multinomial(N,prob/prob.sum(),size=REPS)
            expected=prob@s
            cost=N+counts@c
            raw=counts@s/N
            censored=counts[:,0]
            stop=cost>L
            achieved=np.where(stop,0.,raw)
            spent=np.minimum(cost,L)
            error=achieved-value
            records.append(dict(case=name,budget=L,N=N,limit=m,reps=REPS,P=P,Z=Z,target=value,
                full_cost=full,cap_expectation=expected,cap_bias=expected-value,max_bias=bias,
                mean=achieved.mean(),bias=error.mean(),rmse=np.sqrt((error**2).mean()),mse_bound=mse,
                expected_cost=1.+prob@c,planned_per_start=cost.mean()/N,censor_prob=prob[0],
                censored=int(censored.sum()),overflow=int(stop.sum()),risk_bound=upper,spent=int(spent.sum()),
                cost_95=np.percentile(spent,95),cost_999=np.percentile(spent,99.9)))
            # Population score comparison at identical total trial budget.
            for n in [2,3,4,5,6,8,10,12,14,16]:
                z,var=panel_coeff(mix,n)
                count=L//n
                scores.append(dict(case=name,budget=L,length=n,groups=count,bias=z-value,variance=var,
                    rmse=np.sqrt((z-value)**2+var/count),bias_floor=width(n)/2))
            values.append(achieved)
    a=pd.DataFrame(records)
    a.to_csv(R/'sequential.csv',index=False)
    dump(R/'retry_draws.csv',draws)
    dump(R/'fixed_noise.csv',scores)
    np.savez_compressed(R/'estimates.npz',values=np.array(values))
    check=pd.DataFrame(draws)
    status=dict(seed=SEED,replicates=REPS,experiments=len(records)*REPS,panels=int(a.N.sum())*REPS,
        allocated_trials=int(a.spent.sum()),interrupted=int(a.overflow.sum()),max_estimated_cost=float(a.planned_per_start.max()),
        max_theoretical_cost=float(a.full_cost.max()),max_mean_absolute_bias=float(np.max(abs(a.bias))),
        explicitly_simulated_entries=int(check.n.sum()),explicit_trials=int(check.cost.sum()),
        direct_max_z=float(check[['cost_z','score_z']].abs().values.max()))
    put(R/'cost.json',status)
    print(status)
    print(a.groupby('budget').agg(rmse=('rmse','max'),max_theory=('mse_bound','max'),max_bias=('cap_bias',lambda x:abs(x).max()),stops=('overflow','sum')))
if __name__=='__main__':compare()
