"""Independent re-solve via simultaneous projections, diagonal continuation and dense MINPACK.
No solver iterate is used before completing the independent solve.
"""
from common import *
from check_disk import unpack
from scipy.optimize import root,least_squares
OUT=RES/'retry'
def solve(A,b,bounds,link):
    free=(link<0)&np.isinf(bounds).all(1)
    ids=np.flatnonzero(~free);Q=A[free][:,free];R=A[free][:,~free]
    L=np.linalg.cholesky(Q)
    T=np.linalg.solve(L,np.column_stack([R,b[free]]))
    S=A[~free][:,~free]-T[:,:-1].T@T[:,:-1]
    rhs=b[~free]-T[:,:-1].T@T[:,-1]
    pairs=np.flatnonzero(link[ids]>=0).reshape(-1,2)
    normal=np.searchsorted(ids,link[ids[pairs[:,0]]])
    mu=bounds[ids[pairs[:,0]],1]
    lo,hi=bounds[ids].T
    n=len(ids);I=np.eye(n);D=np.diag(np.diag(S))
    diag=np.diag(S).copy();diag[pairs]=np.mean(diag[pairs],1)[:,None]
    work=0
    def F(x,jac=False):
        u=x-eta*(B@x-rhs);p=np.clip(u,lo,hi)
        t=u[pairs];s=np.linalg.norm(t,axis=1)
        rr=mu*np.maximum(x[normal],0.)
        z=t/np.maximum(1.e-300,s)[:,None]
        p[pairs]=np.minimum(rr,s)[:,None]*z
        if not jac:return x-p
        du=I-eta[:,None]*B
        dp=du*((u>lo)&(u<hi))[:,None]
        for i,xy in enumerate(pairs):
            if s[i]<rr[i]:dp[xy]=du[xy]
            elif s[i]>0. and x[normal[i]]>=0:
                dp[xy]=(rr[i]/s[i])*(np.eye(2)-np.outer(z[i],z[i]))@du[xy]
                dp[xy,normal[i]]+=z[i]*mu[i]
            else:dp[xy]=0
        return I-dp
    winner=None
    for n_reg in [20,40,80]:
        x=np.zeros(n)
        for r in np.r_[np.geomspace(2.,1.e-8,n_reg),0.]:
            B=S+r*D;eta=1./((1.+r)*diag)
            sol=root(F,x,jac=lambda v:F(v,True),method='hybr',options={'xtol':1e-12,'maxfev':1800})
            work+=sol.nfev
            x=sol.x
            if abs(F(x)).max()>max(1.,abs(x).max())*1e-9:
                sol=least_squares(F,x,jac=lambda v:F(v,True),method='lm',ftol=1.e-13,gtol=1.e-13,xtol=1.e-13,max_nfev=1000)
                work+=sol.nfev
                x=sol.x
        score=np.linalg.norm(F(x),np.inf)/max(1.,abs(x).max())
        if winner is None or score<winner[0]:winner=(score,x,n_reg)
        if score<1.e-11:break
    err,x,it=winner
    allx=np.zeros(len(b));allx[ids]=x;allx[free]=np.linalg.solve(L.T,T[:,-1]-T[:,:-1]@x)
    return allx,err,it,work
def main():
    logs=[]
    for a in readtab(OUT/'equations.csv'):
        if a['repair']!='True':continue
        file=OUT/'runs'/a['id']/a['sample']
        A,b,ref,limits,link=unpack(file.read_bytes())
        x,err,it,work=solve(A,b,limits,link)
        diff=abs(x-ref).max()/max(1.,abs(ref).max())
        unique=hashlib.sha256(A.tobytes()+b.tobytes()+limits.tobytes()+link.tobytes()).hexdigest()
        logs.append(dict(id=a['id'],sample=a['sample'],hash=unique,root_error=err,relative_difference=diff,iterations=it,evaluations=work,match=err<1.e-8 and diff<1.e-6))
        print(a['id'],it,work,err,diff)
    table(OUT/'continuation.csv',logs)
    r=dict(n=len(logs),distinct=len({a['hash'] for a in logs}),max_relative=max(a['relative_difference'] for a in logs),max_residual=max(a['root_error'] for a in logs),strict=sum(a['match'] for a in logs))
    print(r);writej(LOG/'retry_independent.json',r)
if __name__=='__main__':main()
