"""Check stored, pre-elimination ODE systems using independent FP64 LAPACK / MINPACK."""
from common import *
from scipy.optimize import root
OUT=RES/'disk_contact'
def unpack(buf):
    from io import BytesIO
    b=BytesIO(buf)
    def pull(t,N):
        return np.frombuffer(b.read(N*np.dtype(t).itemsize),dtype=t)
    n=int(pull('i4',1)[0])
    f=pull('i4',n);bounds=pull('f8',2*n).reshape(n,2);rhs,x=pull('f8',2*n).reshape(n,2).T
    A=np.empty((n,n));A[np.tril_indices(n)]=pull('f8',n*(n+1)//2);A[np.triu_indices(n,1)]=A.T[np.triu_indices(n,1)]
    assert not b.read()
    return A,rhs,x,bounds,f
def independent(buf,tag):
    A,b,x,bounds,f=unpack(buf)
    n=len(x)
    free=(f<0)&np.isinf(bounds).all(1)
    B=A[free,:][:,free];C=A[free,:][:,~free]
    M=A[~free,:][:,~free]
    D=np.linalg.solve(B,np.column_stack([C,b[free]]))
    y0=b[~free]-C.T@D[:,-1]
    S=M-C.T@D[:,:-1]
    ix=np.flatnonzero(~free)
    k=len(ix);t=np.flatnonzero(f[ix]>=0).reshape(-1,2)
    parents=np.searchsorted(ix,f[ix[t[:,0]]])
    mu=bounds[ix[t[:,0]],1]
    lo,hi=bounds[~free].T
    nt=f[ix]<0
    rho=1./np.diag(S)
    rho[t]=np.min(rho[t],axis=1)[:,None]*.92
    def F(v):
        u=v-rho*(S@v-y0)
        w=np.clip(u,lo,hi)
        w[t]=u[t]*np.minimum(1.,mu*np.maximum(v[parents],0.)/np.maximum(np.linalg.norm(u[t],axis=1),1e-40))[:,None]
        return v-w
    # Check uneliminated equalities directly. A tangent sticks iff w_t=0 or
    # the disk is saturated with opposing traction. Normal/hinge also checked.
    w=A@x-b
    equal_res=np.abs(w[free])/(1.+abs(b[free])+abs(A[free])@abs(x))
    v=x[~free];cap=mu*np.maximum(0.,v[parents])
    disk_err=np.max(np.maximum(0.,np.linalg.norm(v[t],axis=1)-cap))
    sf=max(1.,abs(v).max())
    force_err=abs(F(v)).max()/sf
    # Independently solve: initial points use only b, S and bounds. No C++ answers.
    z=np.zeros(k);best=None;na=0
    for initial in [z,np.clip(rho*y0,lo,hi),np.clip(np.linalg.solve(S,y0),lo,hi)]:
        a=root(F,initial,method='hybr',options={'xtol':5e-11,'maxfev':2000})
        na+=a.nfev
        err=abs(F(a.x)).max()
        if best is None or err<best[0]:best=(err,a.x)
        if err<1.e-6:break
    y=best[1]
    diff=abs(y-v).max()/sf
    return dict(sample=tag,n=n,k=k,contacts=len(t),cond_s=np.linalg.cond(S),eq_rel=equal_res.max(),
       cone_err_N=disk_err,projection_rel=force_err,independent_root_rel=best[0]/sf,lambda_delta_rel=diff,
       strict_success=bool(best[0]/sf<1.e-8 and diff<1.e-6),evals=na)
def main():
    z=np.load(OUT/'system_samples.npz')
    arr=[independent(z[name],name) for name in z.files]
    table(OUT/'independent.csv',arr)
    s={k:max(r[k] for r in arr) for k in ['eq_rel','cone_err_N','projection_rel','independent_root_rel','lambda_delta_rel']}
    s.update(n=len(arr),verified=sum(r['strict_success'] for r in arr))
    print(s);writej(OUT/'independent.json',s)
    assert s['eq_rel']<1.e-9 and s['projection_rel']<1.e-7 and s['verified']>len(arr)//2
    checkpoint('disk_equations',**s)
if __name__=='__main__':main()