"""AE. Sharp ambiguity in two-stage logit responses at fixed repeat count.
A row of a mixture is (probability, probability of stage one, conditional success).
"""
from io_apex import *
import numpy as np
import math
import pandas as pd
from scipy.optimize import linprog
from scipy.special import gammaln
from math import pi
from numpy.polynomial import Polynomial,Chebyshev
from itertools import product
from functools import lru_cache
R=OUT/'repeats'
def D(mix,u=1.,v=1.):
    w,p,q=mix.T
    return float(w@(p*q*(-u*(1-p)+v*(1-q))))
def moments(mix):
    w,p,q=mix.T
    z=w@(p*q)
    return np.array([w@p,z,w@(p*p*q),w@(p*q*q)])
def tilt(t,x):
    return t/(t+np.exp(-x)*(1.-t))
def finite(mix,s,u=1.,v=1.):
    w,p,q=mix.T
    return w@(tilt(p,-u*s)*tilt(q,v*s))
def fixed_limits(P,Z,s,u=1.,v=1.):
    B=1.-P+Z
    lo=B*tilt(Z/B,-u*s)
    hi=P*tilt(Z/P,v*s)
    return np.minimum(lo,hi),np.maximum(lo,hi)
def equalities(P,Z):
    if not (0<Z<=P<=1):raise ValueError
    B=1.-P+Z
    return np.array([[B,Z/B,1.],[1-B,1.,0.]]),np.array([[P,1.,Z/P],[1.-P,0.,0.]])
def panel(n,p,q):
    """Column for each latent setting. Rows give the three counts."""
    p,q=np.broadcast_arrays(p,q)
    outcomes=np.column_stack([1.-p,p*(1.-q),p*q])
    counts=np.array([(n-i-j,i,j) for i in range(n+1) for j in range(n+1-i)])
    a=np.exp(gammaln(n+1)-gammaln(counts+1).sum(1))
    z=a[:,None]*np.prod(outcomes[None,:,:]**counts[:,None,:],axis=2)
    np.testing.assert_allclose(z.sum(0),1.,atol=1.e-13,rtol=1.e-12)
    return counts,z
def width(n):
    assert n>=2
    return np.tan(.25*np.pi/n)/(4*n)
def law(n,interior=False):
    """Positive and negative parts of the dual measure."""
    c=np.cos(pi/(2*n))
    p=(c+np.cos(np.arange(n)*pi/n))/(1.+c)
    weights=np.array([1./(t*t*np.prod(t-p[p!=t])) for t in p])
    weights*=(-1)**(n-1)/abs(weights).sum()
    if interior:
        p*=.70
        m=abs(weights)@(p*p)/(abs(weights)@p)
        q=np.array([4.,8.,12.])*m/9.
    else:q=np.array([0.,.5,1.])
    a=(weights[:,None]*np.array([.25,-.5,.25])).ravel()
    panel=np.column_stack([2*abs(a),np.repeat(p,3),np.tile(q,n)])
    plus,minus=panel[a>0],panel[a<0]
    for z in [plus,minus]:
        assert np.all((z>0)&(z<1)) if interior else np.all((z>=0)&(z<=1))
        assert abs(z[:,0].sum()-1.)<1.e-13
    return plus,minus
def residual(n,p):
    c=np.cos(pi/(2*n))
    return 4*width(n)*(-1)**(n-1)*np.cos(n*np.arccos(np.clip((1.+c)*p-c,-1.,1.)))
def approximation(n):
    """Floating-point coefficients are for small n only."""
    c=np.cos(pi/(2*n))
    R=4*width(n)*(-1)**(n-1)*Chebyshev.basis(n).convert(kind=Polynomial)(Polynomial([-c,1.+c]))
    assert abs(R.coef[0])<1.e-10 and abs(R.coef[1]-1.)<1.e-8
    return -R.coef[2:]
def falling(count,k):
    if k==0:return np.ones_like(count,dtype=float)
    return np.prod(count[...,None].astype(float)-np.arange(k),axis=-1)
def coefficient(n,u=1.,v=1.):
    """Unbiased for the polynomial, generally biased for the derivative.
    N=all, A=first passed, C=captured. E[(C)_b(A-b)_a/(N)_{a+b}]=E[r^b p^a].
    """
    counts=panel(n,[.3],[.6])[0]
    K=counts[:,2];A=K+counts[:,1]
    def mom(i,j):return falling(K,j)*falling(A-j,i)/falling(np.array(n),i+j)
    t=mom(0,1)-mom(1,0)/8
    for i,a in enumerate(approximation(n)):
        t+=a*(mom(i,2)-mom(i+1,1)+mom(i+2,0)/8)
    return counts,(v-u)*mom(0,1)+u*mom(1,1)-v*t
def gap_lp(n):
    """Independent direct maximization on a finite subset using only
    trinomial count probabilities and two unit-mass constraints."""
    rng=np.random.default_rng(154072+n)
    x,y=law(n,False)
    pairs=np.unique(np.vstack([x[:,1:],y[:,1:],rng.random((100,2)),np.array(list(product(np.arange(11)/10,np.arange(11)/10)))]),axis=0)
    p,q=pairs.T
    _,a=panel(n,p,q)
    z=np.ones(len(p))
    g=p*q*(p-q)
    A=np.vstack([np.column_stack([a,-a]),np.r_[z,z*0],np.r_[z*0,z]])
    b=np.r_[np.zeros(len(a)),1.,1.]
    # Rotate and scale the equalities. Raw high-order cell probabilities are
    # too small for the solver's default matrix-entry filter. Check the
    # returned solution in the original, untransformed system.
    U,S,Vt=np.linalg.svd(A,full_matrices=False)
    rank=np.count_nonzero(S>1.e-12*S.max())
    assert rank==len(a)+1
    left=Vt[:rank];right=(U.T@b)[:rank]/S[:rank]
    lp=linprog(np.r_[g,-g],A_eq=left,b_eq=right,method='highs',options={'primal_feasibility_tolerance':1.e-10,'dual_feasibility_tolerance':1.e-10})
    if not lp.success:raise ArithmeticError((n,lp.message))
    return -lp.fun,float(abs(A@lp.x-b).max()),len(p)
def check_fixed(max_n=32):
    rows=[];nodes=[];full=[]
    for n in range(2,max_n+1):
        for interior in [False,True]:
            x,y=law(n,interior)
            ax,bx=panel(n,*x[:,1:].T)
            ay,by=panel(n,*y[:,1:].T)
            np.testing.assert_array_equal(ax,ay)
            f=bx@x[:,0];g=by@y[:,0]
            pg=abs(f-g).max()
            P,Z,A,B=moments(x)
            if interior:
                assert D(x)<0<D(y)
                assert abs(D(x)+D(y))<1.e-12
            assert pg<1.e-12
            expected=width(n)*(.7*np.ptp(np.r_[x[:,2],y[:,2]])**2 if interior else 1.)
            gap=D(y)-D(x)
            assert abs(expected-gap)<2.e-13
            z=dict(n=n,interior=int(interior),P=P,Z=Z,left=D(x),right=D(y),total_variation=.5*abs(f-g).sum(),count_error=pg,
                   width=expected,observed_width=gap,abs_error=abs(gap-expected),p_min=min(x[:,1].min(),y[:,1].min()),q_min=min(x[:,2].min(),y[:,2].min()))
            if n<=7 and not interior:
                opt,err,num=gap_lp(n)
                z.update(lp=opt,lp_gap=abs(expected-opt),lp_nodes=num,lp_consistency=err)
                assert abs(expected-opt)<1.e-7
            if n<=12:
                for label,l in zip(('left','right'),(x,y)):
                    for a,b,c in l:nodes.append(dict(n=n,interior=int(interior),law=label,weight=a,p=b,q=c))
                for (a,b,c),d,e in zip(ax,f,g):full.append(dict(n=n,interior=int(interior),miss=a,reach_only=b,success=c,left=d,right=e))
            rows.append(z)
    dump(R/'fixed_width.csv',rows,fields=sorted(set().union(*[set(z) for z in rows])))
    dump(R/'laws.csv',nodes);dump(R/'records.csv',full)
    return pd.DataFrame(rows)
def check_coefficients():
    rows=[]
    rng=np.random.default_rng(690053)
    for n in range(2,17):
        c,k=coefficient(n)
        p,q=rng.random((2,500))
        x,s=panel(n,p,q)
        np.testing.assert_array_equal(x,c)
        mean=k@s
        target=p*q*(p-q)
        e=mean-target
        predicted=residual(n,p)*(8*q*q-8*q+1)/8
        se=np.sqrt(np.maximum((k**2)@s-mean**2,0.))
        rows.append(dict(n=n,bias_bound=width(n)/2,sample_max=float(abs(e).max()),max_error=float(abs(e-predicted).max()),
               max_score=float(abs(k).max()),max_sd=float(se.max())))
        # The table is also a warning about conditioning at larger n.
        assert abs(e-predicted).max()<(1.e-7 if n<=12 else 3.e-4)
    dump(R/'scores.csv',rows)
    return pd.DataFrame(rows)
def check_one():
    rng=np.random.default_rng(278107)
    err=np.zeros(5);finite_pairs=0
    for _ in range(2048):
        m=np.column_stack([rng.dirichlet(np.ones(13)),rng.random((13,2))])
        P,Z,_,_=moments(m);a,b=equalities(P,Z)
        u,v=rng.uniform(.1,2.8,2)
        z=np.r_[-3,-.1,.1,3][None,:]
        x,y=fixed_limits(P,Z,z[0],u,v)
        def test(m):
            w,p,q=m.T
            return w@(tilt(p[:,None],-u*z)*tilt(q[:,None],v*z))
        f=test(m);aa=test(a);bb=test(b)
        d=(finite(m,1.e-5,u,v)-finite(m,-1.e-5,u,v))/2.e-5
        keys=[max((x-f).max(),(f-y).max()),abs(x-np.minimum(aa,bb)).max(),abs(y-np.maximum(aa,bb)).max(),abs(d-D(m,u,v)),max(abs(moments(l)[:2]-[P,Z]).max() for l in (a,b))]
        err=np.maximum(keys,err);finite_pairs+=len(z[0])
    assert err.max()<2.e-9
    return dict(bounded=finite_pairs,extreme_trials=2*finite_pairs,max_errors=err.tolist())
def validate():
    R.mkdir(exist_ok=True)
    a=check_fixed()
    b=check_coefficients()
    s=check_one()
    s.update(max_count=float(a.count_error.max()),max_total=float(a.total_variation.max()),
             max_width=float(a.abs_error.max()),lp_gap=float(a.lp_gap.max()),lp_consistency=float(a.lp_consistency.max()),
             max_coefficient_error=float(b.max_error.max()))
    put(R/'verification.json',s)
    print(s)
    print(a[a.n.le(4)][['n','interior','P','Z','left','right','width','lp']].round(6).to_string(index=False))
    print(b.iloc[::3].round(7).to_string(index=False))
if __name__=='__main__':validate()
