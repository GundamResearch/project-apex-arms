"""A lifted hull for common centroidal forces and moments.
Coordinates use non-dimensional multipliers p=1000*(MPa/Nm) and s=1000*tau.
Axial coordinate a=F/A (MPa), other coordinates in kNm, t=sqrt(3)*T_kNm.
The local squared stress is (a+p.m)^2+s^2*t^2. For equal A, compare all
choices of a,m,t, using the downward extension of conv{(p1,p2,s²)}.
"""
from grid21 import *
from scipy.spatial import ConvexHull

def lift(f):
    X=np.ascontiguousarray(f*1000.)
    X[:,2]**=2
    return X
def halfspaces(X):
    """A polytope H with interior containing zero, H@x <= 1.
    Include vertical walls of the projected hull and the upper envelope.
    """
    q=ConvexHull(X)
    e=q.equations
    e=e[e[:,2]>0.]
    p=ConvexHull(X[:,:2]).equations
    assert np.all(e[:,3]<0.) and np.all(p[:,2]<0.)
    h=-e[:,:3]/e[:,3,None]
    g=np.column_stack([-p[:,:2]/p[:,2,None],np.zeros(len(p))])
    return np.ascontiguousarray(np.vstack([g,h]))
def refset(d,density=1,minimum=48,n0=None,tau_shrink=0.):
    z,v,f,nn=boundary(d)
    if n0:
        # Subset of exact evaluated stations. Include extreme values.
        chosen=[];start=0
        for n in nn:
            count=max(minimum,round(n0*n/max(nn)))
            a=abs(f[start:start+n,2])
            maxima=np.where((a>=np.roll(a,1)) & (a>np.roll(a,-1)))[0]
            chosen.extend(start+np.unique(np.r_[maxima,np.arange(count)*n//count]))
            start+=n
        f=f[chosen]
    elif density>1:f=boundary(d,mult=density)[2]
    f=f.copy();f[:,2]*=(1.-tau_shrink)
    return lift(f)
@lru_cache(None)
def target(j,sigmas=(5.,),n0=144,tau_shrink=0.):
    return np.ascontiguousarray(np.vstack([halfspaces(refset(read21('S',j,w),n0=n0,tau_shrink=tau_shrink))for w in sigmas]))
def hullvalues(P,H,batch=384):
    """Largest affine facet value and active facet at each station."""
    scores=[];indices=[]
    for i in range(0,len(P),batch):
        a=P[i:i+batch]@H.T
        k=np.argmax(a,axis=1)
        scores.append(a[np.arange(len(k)),k]);indices.append(k)
    return np.concatenate(scores),np.concatenate(indices)
def critical(X,H,chunk=128):
    """Return rho so that (p/rho,s²/rho²) is inside H at every point.
    Equivalently 1/rho is the maximum guaranteed common multiplier on moments.
    rho=1 threshold. A pure torque or pure bending ratio may be smaller.
    """
    val=-np.inf
    for start in range(0,len(X),chunk):
        P=X[start:start+chunk]
        a=(P[:,:2]@H[:,:2].T)*.5
        b=P[:,2,None]*H[:,2]
        v=a+np.sqrt(a*a+b)
        p,k=np.unravel_index(int(np.argmax(v)),v.shape)
        if v[p,k]>val:
            val=float(v[p,k]);ii=int(p+start);kk=int(k)
    return val,ii,kk
def ratio_fast(X,H,rtol=4e-13):
    # Dinkelbach-like monotone iteration from a single facet.
    lo=float(np.sqrt(X[:,2].max()*H[:,2].max()))
    for t in range(30):
        u=X/np.array([lo,lo,lo*lo])
        v,k=hullvalues(u,H)
        i=v.argmax()
        j=k[i]
        a=X[i,:2]@H[j,:2]*.5
        b=X[i,2]*H[j,2]
        q=float(a+math.sqrt(a*a+b))
        if abs(q-lo)<rtol*lo:return q,int(i),int(j)
        lo=q
    return critical(X,H)
def vmax(X,q):
    return float(np.sqrt(np.max((q[0]+X[:,:2]@q[1:3])**2+X[:,2]*q[3]**2)))
def separator(A,B,H,cert):
    """An explicit finite force vector when B falls outside the downward hull.
    Here A and B contain lifted points. Scale the separating vector using
    a finite axial stress so that the quadratic remainder cannot close the gap.
    """
    rho,i,k=cert
    if rho<=1+1e-10:return
    h=H[k]
    margin=float(B[i]@h-(A@h).max())
    assert margin>0
    g=A[:,:2]@h[:2]
    a=max(1.,float(np.max(abs(g)))/math.sqrt(2.*margin))
    q=np.array([a,h[0]/(2*a),h[1]/(2*a),math.sqrt(h[2])])
    assert vmax(B,q)>vmax(A,q)
    return q
def simple_test():
    # Manufactured case where both separate criteria tie yet the joint rule fails.
    # A has high torsion only at the centre. B puts it at a bending extreme.
    a=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1]],dtype=float)
    b=a.copy()
    b[0,2]=1
    E=halfspaces(a);c=critical(b,E);q=separator(a,b,E,c)
    assert abs(c[0]-(1+math.sqrt(5))/2)<1e-12
    print('p-only and torque-only equal. Joint witness',q,'ratio',vmax(b,q)/vmax(a,q),'rho',c[0])
    rng=np.random.default_rng(20261216)
    count=0
    for _ in range(65):
        x=rng.normal(size=(61,2));x-=x.mean(0)
        y=np.c_[x,rng.uniform(.07,1.5,size=len(x))]
        E=halfspaces(y)
        assert np.max(y@E.T)<=1+1e-10
        a=np.c_[rng.normal(size=(49,2)),rng.uniform(.1,1.6,size=49)]
        rho,i,k=critical(a,E)
        assert abs(rho-ratio_fast(a,E)[0])<1.e-9
        if rho>1+1e-10:
            w=separator(y,a,E,(rho,i,k));count+=1
            assert vmax(a,w)>vmax(y,w)
        W=rng.normal(size=(510,4))
        zz=a.copy();zz[:,:2]/=rho;zz[:,2]/=rho*rho
        calc=lambda t:np.max((t[:,:2]@W[:,1:3].T+W[:,0])**2+t[:,2,None]*W[:,3]**2,axis=0)
        assert (calc(zz)<=calc(y)+1e-9).all()
    print('compared 65 random clouds. Strict counterexamples',count)
if __name__=='__main__':simple_test()
