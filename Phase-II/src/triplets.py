"""AV. Three repeated opportunities. Adversarial disruption and a one-bit vote."""
from io_apex import *
from invasion import spec,BASELINE,M0
from itertools import product
from math import log,log1p,ceil,comb
from scipy.special import betainc
from scipy.optimize import linprog
import numpy as np,pandas as pd,sys
AV=OUT/'triplets'
TRIALS=(1.,.90,.75,.5,.25,.10,.05)
OUTCOMES=np.array(list(product(range(3),repeat=3)))
SCORES=dict(stage=np.arange(3),reach=np.array([0,1,1]),capture=np.array([0,0,1]))
def params(P,key,side):
    r=.5 if key=='AO' else .25
    v=r*P*(1.-P)
    if key=='AO':
        u=(.375*(1.-2.*P)+side*.9/8.)*P*(1.-P)
    else:
        c,d=(.8,.3125) if side<0 else (.3125,.8)
        u=v*(d*(1.-P)-c*P)
    return np.array([1.,P,P*P+v,u+3*P*v+P**3])
def direct(a,i,j):
    return sum((-1)**k*comb(j,k)*a[i+k] for k in range(j+1))
def shared(p,q,n):
    out=[]
    for w in product(range(3),repeat=n):
        i,j,k=(w.count(a) for a in range(3))
        out.append(direct(p,j+k,i)*direct(q,k,j))
    t=np.array(out).reshape((3,)*n)
    assert t.min()>0. and abs(t.sum()-1.)<1.e-12
    return t
def panels(P,Q,key):
    sides=[]
    for o in (-1,1):
        p=params(P,key,o);q=params(Q,key,o)
        sides.append(shared(p,q,3))
    m=shared(p,q,1);k=shared(p,q,2)
    for t in sides:np.testing.assert_allclose(t.sum(0),k,atol=5.e-14,rtol=0.)
    J=np.einsum('i,j,k->ijk',m,m,m)
    K=np.einsum('ij,k->ijk',k,m)
    return np.stack([J,K,K.transpose(0,2,1),K.transpose(2,0,1),*sides]).reshape(6,-1)
def project(A,style):
    lookup=SCORES[style]
    code=lookup[OUTCOMES]
    label,ix=np.unique(code,axis=0,return_inverse=True)
    ix=ix.ravel()
    mat=np.eye(len(label))[ix]
    B=A@mat
    classes,ind=np.unique(np.sort(label,axis=1),axis=0,return_inverse=True)
    Z=np.eye(len(classes))[ind.ravel()]
    data=B@Z
    assert np.max(abs(data[1:4]-data[1]))<1.e-13
    return B,data[[0,1,4,5]],classes,mat@Z
def solve(V):
    j,k,low,high=V;m=len(j)
    z=linprog(np.r_[np.zeros(m),-1.],A_ub=np.stack([np.r_[-high,1.],np.r_[low,1.]]),
        b_ub=np.zeros(2),A_eq=np.column_stack([V[:2],np.zeros(2)]),b_eq=np.zeros(2),
        bounds=[(-1.,1.)]*m+[(None,None)],method='highs-ds',options={'dual_feasibility_tolerance':1.e-10,'primal_feasibility_tolerance':1.e-10})
    if not z.success:raise RuntimeError(z.message)
    x=z.x[:-1]
    # Orthogonal projection removes numerical departure from neutrality.
    u=np.linalg.qr(V[:2].T)[0];x=x-u@(u.T@x);x/=max(1.,abs(x).max())
    lower=min(high@x,-low@x);eps=max(abs(j@x),abs(k@x))
    alpha=np.clip(-z.ineqlin.marginals[0],0.,1.)
    a,b=-z.eqlin.marginals
    upper=np.sum(abs(alpha*high-(1.-alpha)*low-a*j-b*k))
    assert eps<1.e-12 and -1.e-12<upper-lower<2.e-8,(upper,lower,eps,alpha,a,b)
    return x,dict(gamma=max(0.,lower),upper=upper,alpha=alpha,a=a,b=b,neutral=eps,duality=upper-lower)
def error(n,gamma):
    assert n%2==1 and n>=1
    return float(betainc((n+1)/2,(n+1)/2,.5*(1.-gamma)))
def votes(gamma,e=.05):
    if gamma<2.e-6:return None
    a,b=0,1
    while error(2*b-1,gamma)>e:b*=2
    while b-a>1:
        c=(a+b)//2
        if error(2*c-1,gamma)>e:a=c
        else:b=c
    N=2*b-1
    assert error(N,gamma)<=e and (N==1 or error(N-2,gamma)>e)
    return N
def mixture(B,s):
    return (1.-s)**2*B[0]+s*(1.-s)*(B[1]+B[3])+s*s*B[4:]
def comparison(B,s,e=.05):
    x,y=mixture(B,s)
    z=.5*s**4*np.sum(((B[4]-B[5])/(np.sqrt(x)+np.sqrt(y)))**2)
    if z==0.:return dict(needed=np.inf,known=np.inf,deficit=0.,coef=0.)
    return dict(needed=ceil(log(4*e*(1.-e))/(2*log1p(-z))),known=ceil(log(2.*e)/log1p(-z)),deficit=z,coef=z/s**4)
def coordinates(key):
    a=spec(BASELINE,'log' if key=='AO' else 'ends')
    for i,(p,q) in enumerate(zip(np.exp(-a.t),np.exp(a.t-a.s))):
        yield dict(study=key,cell=i,kg=a.masses[i//8]*M0,defence=a.grid[i%8],P=p,Q=q)
def surveys():
    stats=[];risk=[];scores=[]
    for key in ['AN','AO']:
        for m in coordinates(key):
            A=panels(m['P'],m['Q'],key)
            for outcome in SCORES:
                info=dict(**m,outcome=outcome)
                B,V,classes,Z=project(A,outcome)
                x,diag=solve(V)
                w=Z@x;eps=np.max(abs(A[:4]@w));margin=min(-A[4]@w,A[5]@w)
                assert abs(margin-diag['gamma'])<1.e-9 and eps<2.e-12
                stats.append(dict(**info,**diag,low=-A[4]@w,high=A[5]@w))
                for record,xx in zip(classes,x):
                    scores.append(dict(study=key,cell=m['cell'],outcome=outcome,record='r'+''.join(map(str,record)),
                        score=xx,vote_high=(1+xx)/2))
                for s in TRIALS:
                    rate=max(0.,s*s*margin-(1.-s*s)*eps-2.e-13)
                    N=votes(rate)
                    r=comparison(B,s)
                    risk.append(dict(**info,s=s,same=s*s,**r,gamma=diag['gamma'],effective=rate,votes=N,
                        upper_error=error(N,rate) if N else np.nan,score_bound=ceil(2*log(20)/rate**2) if rate>2.e-6 else np.nan))
    d=pd.DataFrame(stats);v=pd.DataFrame(risk)
    d.to_csv(AV/'cells.csv',index=False);v.to_csv(AV/'counts.csv',index=False);dump(AV/'ballot.csv',scores)
    summary=[]
    for (key,out,s),f in v.groupby(['study','outcome','s']):
        i=f.loc[f.deficit.idxmax()];j=f.loc[f.gamma.idxmax()]
        # Medians include the declared right-censored, extremely weak designs as infinite.
        summary.append(dict(study=key,outcome=out,s=s,lambda_min=s*s,cells=len(f),full_cell=int(i.cell),vote_cell=int(j.cell),
             kg=j.kg,defence=j.defence,needed=int(i.needed),known=int(i.known),votes=int(j.votes),n_attempts=3*int(j.votes),
             median=f.votes.fillna(np.inf).median(),weak=int(f.votes.isna().sum()),error=j.upper_error,gamma=j.gamma,
             score_bound=int(j.score_bound),ratio=j.votes/i.needed,coef=i.coef))
    t=pd.DataFrame(summary)
    t.to_csv(AV/'best.csv',index=False)
    g=t[t.outcome=='stage']
    decisions=dict(AV1=bool(g[g.s==1.].votes.max()<=250),AV2=bool(g[g.s==.1].needed.min()>10000),
         closure=float(d.neutral.max()),duality=float(d.duality.abs().max()),cells=len(d),comparisons=len(v))
    put(AV/'status.json',decisions)
    print(decisions)
    print(t[(t.s.isin([1.,.5,.1]))|((t.outcome=='stage')&(t.s==.75))][['study','outcome','s','vote_cell','kg','defence','needed','known','votes','gamma','median','weak']].round(5).to_string(index=False))
if __name__=='__main__':
    AV.mkdir(exist_ok=True)
    surveys()
