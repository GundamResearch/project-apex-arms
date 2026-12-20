"""AO. Direct integration of the two latent densities and matched record distributions."""
from curvature_trial import *
import math
from probes import full,value,curve
from scipy.special import expit,logit
def weights(P,n,sign,m):
    # A real nonnegative expression for the boundary density. Midpoint integration
    # is performed on half a circle. Derivation uses Re[(1+x)/(1-x)].
    theta=np.pi*(np.arange(m)+.5)/m;z=np.exp(1j*theta);q=(2.*P-1.)[:,None]
    A=(1.-q*q)*(1.-sign*sign)
    den=1.-q*z+sign*z**n*(q-z)
    d=A/(den.real**2+den.imag**2)/m
    return .5*(1.+z.real),d
def integrate(P,n,eta):
    m=1024
    while m<=2**20:
        x,w=weights(P,n,eta,m)
        if max(abs(w.sum(1)-1.))<1.e-11:break
        m*=2
    assert m<=2**20
    powers=np.vander(x,n+2,increasing=True)
    mm=w@powers
    d=np.array([-3.,-1.1,-.2,0.,.5,1.7,3.])
    vals=w@(x[:,None]/(x[:,None]+(1.-x[:,None])*np.exp(-d)))
    prediction=expit(logit(P)[:,None]+value(d,np.zeros(n-1),eta))
    err=np.max(abs(vals-prediction))
    rec=dict(m=m,positivity=w.min(),mass=np.max(abs(mm[:,0]-1)),mean=np.max(abs(mm[:,1]-P)),delta=err)
    return mm,rec
def product(U,j,i):
    return sum((-1)**h*math.comb(j,h)*U[:,i+h] for h in range(j+1))
def counts(U,V,n):
    # Entries are probabilities for single ordered records, with their multiplicity.
    ans=[];mult=[]
    for a in range(n+1):
        for b in range(n-a+1):
            c=n-a-b
            ans.append(product(U,a,b+c)*product(V,b,c))
            mult.append(math.comb(n,a)*math.comb(n-a,b))
    y=np.column_stack(ans)
    assert y.min()>-3.e-10 and abs(y@mult-1).max()<1.e-9
    return y,np.asarray(mult)
def verify():
    a=Factorization(basis(BASELINE,designs()['log']))
    P=np.r_[np.exp(-a.t),np.exp(a.t-a.s)]
    rng=np.random.default_rng(4535453);rows=[]
    for k,eta in [(1,.25),(1,.5),(1,.75),(1,.9),(1,.975),(2,.9),(3,.9),(5,.9)]:
        n=k+1;case=Plan('main',32,k=k,eta=eta)
        A,lo=integrate(P,n,-eta)
        B,hi=integrate(P,n,eta)
        eps=np.max(abs(A[:,:-1]-B[:,:-1]))
        off=(B[:,-1]-A[:,-1])
        check=max(abs(off-eta*P*(1.-P)/4.**(n-1)))
        law0,mul=counts(A[:a.n],A[a.n:],n)
        law1,_=counts(B[:a.n],B[a.n:],n)
        tv=.5*np.max(abs(law1-law0)@mul)
        err=0.;rank=np.inf;side=[]
        for arm in ('minus','plus'):
            p=curves(case,arm,a)
            for v in ([False,True] if has_simd() else [False]):
                q=engine_i(a,p,v)
                low,high=q.m.bounds.T
                if not side:y=np.r_[rng.uniform(low,high,(1024,3)),np.zeros((1,3)),low[None],high[None]]
                other=full(a,p,y)
                err=max(err,np.max(abs(q.m.evaluate(y)-other)/np.maximum(1.e-14,abs(other))))
                side.append(np.asarray(curve(a,p,y)))
        if k%2==1:rank=min((side[-1]-side[0]).ravel())
        else:rank=np.nan
        row=dict(k=k,panel=n,eta=eta,cells=a.n,strings=3**n,minus=lo['m'],plus=hi['m'],max_weight_error=max(lo['mass'],hi['mass']),
           moment=eps,next_moment=check,min_next=off.min(),rate=max(lo['delta'],hi['delta']),
           record_tv=tv,ordered_gap=rank,max_relative_c=err,body_samples=len(y)*len(side))
        rows.append(row)
        assert max(eps,check,err,tv,row['rate'])<5.e-9 and min(off)>0 and not rank<0.
        print(row,flush=True)
    dump(DEST/'independent.csv',rows)
if __name__=='__main__':verify()
