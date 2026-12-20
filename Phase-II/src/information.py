"""X. How informative could observations over a continuum of masses be?
All rates are abstract probabilities conditional on a defined encounter.
"""
from identified import *
from scipy.stats import binom
from dataclasses import dataclass
from math import ceil
import mechanics as body
def body_band(a,span):
    """Bounds on the movement slopes on x in [log(1-b),log(1+b)].
    At h=z=0 yaw after removing M^(5/3) is A + B d + C d^2 + D/d + E sqrt(d) + F/sqrt(d).
    This follows from centres affine in d and d^(-1/2), axial variance d^2 and
    transverse variance 1/d and their cross terms. Fit the six basis functions,
    then cross-check at a further 13 full-tensor evaluations.
    """
    assert 0<span<=.55
    w=a.w
    x=np.log([1.-span,1.+span])
    d0,d1=sorted(np.exp(w.distal*x))
    def yaw(d):
        d=np.array(d)
        return body.shell(np.zeros_like(d),np.zeros_like(d),np.log(d),tail=w.tail,distal=w.distal,
                     balance=w.balance)['yaw_kgm2']
    def basis(d):return np.stack([np.ones_like(d),d,d*d,1./d,np.sqrt(d),1./np.sqrt(d)],axis=1)
    check=np.linspace(.78,1.26,13)
    d=np.array([.22,.4,.72,1.18,1.85,3.4])
    u=np.linalg.solve(basis(d),yaw(d))
    err=float(abs((basis(check)@u)/yaw(check)-1.).max())
    assert err<5.e-12,(err,u)
    Ylo=(basis(np.array([d0,d1]))*u).min(0).sum()
    den=abs(u[1])*d1+2.*abs(u[2])*d1*d1+abs(u[3])/d0+.5*abs(u[4])*np.sqrt(d1)+.5*abs(u[5])/np.sqrt(d0)
    step=(body.seg('Right','MTP')-body.seg('Right','Knee'))[2]
    Hlo=min(body.H0-(d0-1)*step,body.H0-(d1-1)*step)
    assert Ylo>0 and Hlo>0
    yaw_slope=-2/3+abs(w.distal)*den/Ylo
    acc_slope=-1/3+abs(w.distal)*d1*abs(step)/Hlo
    upper=w.turnslope*(.7*w.turn_gain*yaw_slope+.3*acc_slope)
    lower=w.biteslope*(w.inc*w.exp_bite+1.-w.inc)
    assert upper<0<lower
    u,v,_=a.mv(x[:,None]*np.eye(3)[0])
    assert u[1]<0<u[0] and v[0]<0<v[1]
    return u,v,dict(upper_A=upper,lower_B=lower,yaw_fit=err)
def log_prob(s,t,u,v):
    return -np.log1p(np.expm1(t)*np.exp(-u))-np.log1p(np.expm1(s-t)*np.exp(-v))
def inverse(s,u,v,logP):
    """Analytic inverse of one product observation. Clip to feasible endpoints."""
    sign=np.sign(v)
    assert u*v<0.
    # Multiplying both sides of the quadratic by sign(v) gives leading
    # coefficient positive, constant term negative. Use a stable root.
    Z=np.exp(s);a=np.expm1(u);b=np.expm1(v)
    B=sign*b;C=-sign*a*Z
    L=log_prob(s,0.,u,v);H=log_prob(s,s,u,v)
    ell=np.clip(logP,np.minimum(L,H),np.maximum(L,H))
    W=sign*(np.exp(u+v-ell)-Z-a*b)
    D=np.sqrt(W*W+4.*B*C)
    root=np.where(W>=0.,(D+W)/(2.*B),2.*C/(D-W))
    return np.clip(np.log(root),0.,s)
def bands(a,network,U,V,epsilon,t0=None):
    """Tighten all cells using both extremes of the body-mass interval."""
    if t0 is None:t0=a.t
    e=np.asarray(epsilon)[...,None]
    l,h=network.lower,network.upper
    for u,v in zip(U,V):
        p=log_prob(a.s,t0,u,v)
        lower=inverse(a.s,u,v,p+np.sign(v)*e)
        upper=inverse(a.s,u,v,p-np.sign(v)*e)
        l=np.maximum(l,lower);h=np.minimum(h,upper)
    D=network.D[:-1,:-1]
    # Ground t0=0 is already accounted for in L,H.
    L=np.max(l[...,None,:]-D,axis=-1)
    H=np.min(h[...,None,:]+D.T,axis=-1)
    if np.max(L-H)>2.e-12 or np.max(L-t0)>2.e-12 or np.max(t0-H)>2.e-12:raise ArithmeticError('infeasible band')
    return L,H
def required_radius(a,box,u,v,stock,n):
    """Smallest log tolerance of a complete mass-response curve permitting zero.
    Returns +inf for signs forced by the base information alone.
    """
    f,W,*_=group_grad(a,stock,n)
    assert W.min()>=-1.e-12
    g0=f(a.t);amb=(f(box.upper)<0)&(f(box.lower)>0)
    need=np.full_like(g0,np.inf)
    cap=0.
    for c,d in zip(u,v):
        for t in [box.lower,box.upper]:
            cap=max(cap,float(abs(log_prob(a.s,t,c,d)-log_prob(a.s,a.t,c,d)).max()))
    if not any(amb):return need
    constant=f(np.zeros_like(a.s))-W@((1.-np.exp(-a.s))*mass_tangent(a)[1])
    y,z=mass_tangent(a)[:2]
    high=np.full(np.sum(amb),cap)
    low=high*0.
    for _ in range(28):
        eps=(high+low)/2.
        L,H=bands(a,box,u,v,eps)
        t=np.where(g0[amb,None]>0,H,L)
        g=constant[amb]+np.sum(W[amb]*((1.-np.exp(-t))*y+(1.-np.exp(t-a.s))*z),axis=1)
        flip=(g*g0[amb]<=0)
        low=np.where(flip,low,eps);high=np.where(flip,eps,high)
    need[amb]=high
    return need
def bayes(n,p,q):
    """Optimal equal-prior error for iid Bernoulli counts (analytical cutoff)."""
    p,q=min(p,q),max(p,q)
    assert 0<p<=q<1
    if p==q:return .5
    k=np.floor(n*np.log((1-p)/(1-q))/(np.log(q/p)+np.log((1-p)/(1-q))))
    return float(.5*(binom.sf(k,n,p)+binom.cdf(k,n,q)))
def enough(p,q,target=.05):
    lo,hi=0,1
    while bayes(hi,p,q)>target:
        lo=hi;hi*=2
        if hi>2**48:raise ArithmeticError
    while lo+1<hi:
        n=(lo+hi)//2
        if bayes(n,p,q)>target:lo=n
        else:hi=n
    return hi
def angular(p):return np.arcsin(np.sqrt(p))
def distinguish(a,t1,t2,span,m=256,eta=.05):
    """Upper-bound the largest Bernoulli angular gap over a continuum.
    Return a necessary sample size against any adaptive design and
    sufficient sizes with explicit fixed-cell designs.
    """
    u,v,extras=body_band(a,span)
    x=np.linspace(*np.log([1.-span,1.+span]),m+1)
    u,v,_=a.mv(x[:,None]*np.eye(3)[0])
    assert (np.diff(u)<0.).all() and (np.diff(v)>0.).all()
    one=log_prob(a.s,t1,u[:,None],v[:,None])
    two=log_prob(a.s,t2,u[:,None],v[:,None])
    # Upper envelope on a segment. Angular gap is increasing in both the
    # larger probability and the absolute log ratio for fixed other input.
    mx=np.maximum(log_prob(a.s,t1,u[:-1,None],v[1:,None]),log_prob(a.s,t2,u[:-1,None],v[1:,None]))
    diff=abs(one-two)
    sep=np.maximum(diff[:-1],diff[1:])
    angle=angular(np.exp(mx))-angular(np.exp(mx-sep))
    exact=abs(angular(np.exp(one))-angular(np.exp(two)))
    top=float(angle.max())+2.e-12
    assert exact.max()<=top
    # Ceiling of lower bound. A conservative floating point guard.
    rho=np.cos(top)
    N=ceil(np.log(4.*eta*(1.-eta))/(2.*np.log(rho))-1.e-5)
    i,j=np.unravel_index(exact.argmax(),exact.shape)
    k=abs(angular(np.exp(-t1))-angular(np.exp(-t2))).argmax()
    p0,p1=np.exp(-t1[k]),np.exp(-t2[k])
    p,q=np.exp(one[i,j]),np.exp(two[i,j])
    attainable=enough(p,q,eta)
    suff=enough(p0,p1,eta)
    assert attainable>=N
    return dict(**extras,span=span,nodes=m+1,cell=int(j),mass_ratio=np.exp(x[i]),p=p,q=q,largest_angle=exact.max(),bound_angle=top,
                first_stage_cell=int(k),stage_down=p0,stage_up=p1,needed=N,fixed_enough=attainable,stage_enough=suff,
                error_512_at_least=.5*(1-np.sqrt(1.-rho**1024)),stage_error_512=bayes(512,p0,p1),
                max_log=diff.max(),max_absolute_upper=(np.exp(mx)*-np.expm1(-sep)).max(),max_absolute_grid=abs(np.exp(one)-np.exp(two)).max())
def examples():
    rows=[]
    for j in ['ends','log']:
        a=Factorization(basis(BASELINE,designs()[j]))
        for tag in ['label','local']:
            box=a.bounds(tag)
            t1=.1*a.t+.9*box.upper;t2=.1*a.t+.9*box.lower
            for span in [.025,.05,.10,.20,.40]:
                rows.append(dict(spectrum=j,restriction=tag,**distinguish(a,t1,t2,span)))
    return pd.DataFrame(rows)
if __name__=='__main__':
    f=examples()
    print(f[['spectrum','restriction','span','needed','fixed_enough','stage_enough','max_absolute_upper','error_512_at_least']].round(6).to_string(index=False))