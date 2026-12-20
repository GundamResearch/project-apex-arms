"""Independent diagnostic of numerical enclosures and discrete decision error."""
from shape_information import *
from scipy.special import gammaln,logsumexp
from scipy.optimize import minimize_scalar
def mass_check():
    a=Factorization(basis(BASELINE,designs()['log']))
    b=a.bounds('local')
    d=.1*a.t+.9*b.upper;u=.1*a.t+.9*b.lower
    r=distinguish(a,d,u,.05,m=8192)
    box=assess(a,d,u,.05,0.,0.,8192,checks=1)
    f=pd.read_csv(RX/'designs.csv')
    z=f[(f.block==-1)&(f.spectrum=='log')&(f.span==.05)].iloc[0]
    assert r['needed']==z.needed
    assert abs(r['needed']-box['necessary'])<=1
    assert z.stock_n==89
    # Direct sums using log masses on the binomial sample space.
    def exact(n,p,q):
        k=np.arange(n+1);C=gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)
        y=lambda x:k*np.log(x)+(n-k)*np.log1p(-x)
        return .5*np.exp(logsumexp(C+np.minimum(y(p),y(q))))
    trial_numbers=[]
    for key,p,q,n in [('stock',z.stock_down,z.stock_up,z.stock_n),('grid',z.p,z.q,z.fixed_enough),('stage',z.stage_down,z.stage_up,z.stage_enough)]:
        n=int(n)
        for m in (n-1,n):
            e=exact(m,p,q);dif=abs(e-bayes(m,p,q))
            assert dif<2.e-11 and ((m==n)==(e<=.05))
            trial_numbers.append(dict(rule=key,n=m,p=p,q=q,average_error=e,algorithm_gap=dif))
    dump(RX/'binomial_check.csv',trial_numbers)
    # Confirm against direct 25-region evaluation on a dense grid (not the
    # interval arithmetic or closed-form implementation of the log probability).
    x=np.log(np.linspace(.95,1.05,8193))
    data=x[:,None]*np.eye(3)[0]
    deltas=a.mv(data)
    p=a.evaluate(data,d)[:,:a.n]/deltas[-1][:,None]
    q=a.evaluate(data,u)[:,:a.n]/deltas[-1][:,None]
    dist=.5*((np.sqrt(p)-np.sqrt(q))**2+(np.sqrt(1.-p)-np.sqrt(1.-q))**2)
    lower=1.-np.cos(z.bound_angle)
    assert dist.max()<=lower+1.e-14
    j,k=np.unravel_index(np.argmax(dist),dist.shape)
    # Check integer rounding on the conservative numerical bound
    def error(n,c):return .5*(1.-np.sqrt(1.-np.cos(c)**(2.*n)))
    exp0=error(z.needed-1,z.bound_angle);exp1=error(z.needed,z.bound_angle)
    assert exp0>.05 and exp1<=.05
    put(RX/'audit.json',dict(needed=int(r['needed']),alternative=int(box['necessary']),bound_4907=float(exp0),bound_4908=float(exp1),
        angle_slack=float(z.bound_angle/r['largest_angle']-1.),full_body_trials=int(p.size),
        max_H2=float(dist.max()),upper_H2=float(lower),mass_ratio=float(np.exp(x[j])),cell=int(k),
        log_contrast_max=float(abs(np.log(p)-np.log(q)).max()),at_fixed_n_512=float(error(512,z.bound_angle))))
    print(get(RX/'audit.json'))
if __name__=='__main__':mass_check()