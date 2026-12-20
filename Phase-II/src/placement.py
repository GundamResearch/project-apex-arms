"""Exact one-observation design for the log-mass gradient interval in test S.
This is an information calculation. No measurements from live animals are proposed.
"""
from identified import *
from scipy.special import expit
from scipy.optimize import brentq
from scipy.stats import binom,beta
from functools import lru_cache
R=OUT/'placement'
def updated(b,i,value,error=0.):
    """Observe t_i with absolute tolerance error. All paths use the ground node."""
    if value+error<b.lower[i]-1e-10 or value-error>b.upper[i]+1.e-10:raise ValueError('infeasible observation')
    hi=np.minimum(b.upper,value+error+b.D[i,:-1])
    lo=np.maximum(b.lower,value-error-b.D[:-1,i])
    return lo,hi
def conditional(b,i,s,g,x,e=0.):
    l,h=updated(b,i,x,e)
    return g.value(s,h),g.value(s,l)
def worst(b,i,s,deriv,e=0.):
    """Exact maximizer of the remaining width over all possible readings.
    Multiple rows of weights can be projected in a batch.
    """
    A,B,W=deriv
    assert A<0<B and W.min()>-1.e-11
    L,H=b.lower,b.upper
    src,dst=b.D[:-1,i]+e,b.D[i,:-1]+e
    a,b0=L[i]-e,H[i]+e
    x=np.unique(np.clip(np.r_[a,b0,L+src,H-dst],a,b0))
    l=np.maximum(L[None,:],x[:,None]-src)
    h=np.minimum(H[None,:],x[:,None]+dst)
    assert np.max(l-h)<2.e-10
    def variable(t):return -A*np.exp(-t)-B*np.exp(t-s)
    at_break=W@(variable(l)-variable(h)).T
    hits=np.argmax(at_break,axis=-1)
    ans=at_break[np.arange(len(W)),hits]
    out=x[hits].copy()
    if len(x)<2:return ans,out
    y=.5*(x[1:]+x[:-1])
    al=y[:,None]-src>L
    ah=y[:,None]+dst<H
    alpha=W@(-A*(al*np.exp(src)-ah*np.exp(-dst))).T
    beta_=W@(-B*np.exp(-s)*(al*np.exp(-src)-ah*np.exp(dst))).T
    fixed=W@((~al)*variable(L)-(~ah)*variable(H)).T
    # Interior stationary maximum requires both coefficients negative.
    ii,jj=np.where((alpha<0.)&(beta_<0.))
    if len(ii):
        root=.5*(np.log(-alpha[ii,jj])-np.log(-beta_[ii,jj]))
        ok=(root>x[jj])&(root<x[jj+1])
        pos=ii[ok];piece=jj[ok]
        if len(pos):
            vv=fixed[pos,piece]-2.*np.sqrt(alpha[pos,piece]*beta_[pos,piece])
            # Resolve several interior locations per row. Lower index in ties.
            for q,t,u in zip(pos,root[ok],vv):
                if u>ans[q]+1.e-14:ans[q]=u;out[q]=t
    return np.maximum(ans,0.),out
def placement(a,b,stock,num,err=0.):
    fn,W,condition,z=group_grad(a,stock,num)
    d=mass_tangent(a)
    initial=fn(b.lower)-fn(b.upper)
    results=[worst(b,i,a.s,(d[0],d[1],W),err) for i in range(a.n)]
    width,examples=[np.stack(v,axis=1) for v in zip(*results)]
    if np.max(width-initial[:,None])>1.e-10:raise ArithmeticError
    best=np.argmin(np.round(width,12),axis=1)
    return fn,W,initial,width,best,examples
def invert(s,off,a,b):
    """Invert conditional total performance at an off-reference logit change pair."""
    if a*b>=0.:raise ValueError('opposite signs required')
    y=lambda t:shifted(t,a)*shifted(s-t,b)
    lo=y(0.);hi=y(s)
    if off<=min(lo,hi):return float(s if hi<lo else 0.)
    if off>=max(lo,hi):return float(s if hi>lo else 0.)
    return brentq(lambda t:y(t)-off,0.,s,xtol=1.e-13)
def pilot():
    for kind in ('ends','log'):
        s=Factorization(basis(BASELINE,designs()[kind]))
        cap,stock,r,n=collect_shapes(s.m)
        for family in ['ordered','label','local']:
            b=s.bounds(family)
            for error in [0.,.05]:
                f,W,start,loss,ix,eg=placement(s,b,stock,n,error)
                most=np.argmax(stock.reshape(len(n),-1)*s.reference[:s.n],axis=1)
                j=np.where(GRID==.735)[0][0]
                print(kind,family,error,'site',int(ix[j]//8),s.grid[ix[j]%8],
                    'anchor reductions',np.round(1.-loss[j,[ix[j],most[j]]]/start[j],3),
                    'mean',np.round([1.-np.mean(loss.min(1)/start),1.-np.mean(loss[np.arange(len(n)),most]/start),1.-np.mean(loss.mean(1)/start)],3))
if __name__=='__main__':pilot()
