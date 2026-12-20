"""BS4 Fixed allocation robust to simultaneous contact-normal errors on all points.
Independent primal validation and support-function dual estimate.
"""
import numpy as np,clarabel
from scipy.sparse import csc_matrix
from contact_socp import direction,parameters,DIRECTION,frame
def available(e,caps,delta,reach):
    """Support function of the intersection over possible contact normals.
    Tangent direction is parallel to the probe tangent at an optimal response.
    For beta >= delta, value along a beta ray is affine in tan(beta-delta).
    """
    a=e[:,0];b=np.linalg.norm(e[:,1:],axis=1)
    beta=np.minimum(reach,np.minimum(delta,np.arctan2(b,a)))
    v=a*np.cos(beta)+b*np.sin(beta)
    w=(a*np.cos(reach)+b*np.sin(reach))/np.cos(np.maximum(0.,reach-delta))
    return caps*np.maximum(0.,np.maximum(v,w))
def capcheck(f,d):
    a=f[:,0];b=np.linalg.norm(f[:,1:],axis=1)
    total=np.hypot(a,b)
    z=np.where(a>=total*np.cos(d),total,a*np.cos(d)+b*np.sin(d))
    return z
def robust(G,caps,line,err,limits=None,mu=1.,tol=2.e-9,proof=False):
    m=G.shape[1]//3
    d=np.broadcast_to(np.deg2rad(err),(m,)).astype('f8')
    reach=np.arctan(np.broadcast_to(mu,(m,)))-d
    if np.any(reach<=0.) or np.min(d)<0.:raise ValueError('nonpositive residual cone opening')
    c=np.tan(reach)
    full=np.flatnonzero(d>0.);base=np.flatnonzero(d==0.)
    fcount=len(full);basecount=len(base)
    km=0 if limits is None else len(limits[1])
    nv=3*m+fcount+1
    q=np.zeros(nv);q[-1]=-1.
    rd=G.shape[0]
    nonnegative=km+m
    rows=rd+nonnegative
    outer=rows+3*m
    mat=np.zeros((outer+4*fcount,nv));b=np.zeros(len(mat))
    mat[:rd,:3*m]=G
    mat[:rd,-1]=line
    if km:mat[rd:rd+km,:3*m],b[rd:rd+km]=limits
    if basecount:
        sel=rd+km+np.arange(basecount)
        mat[sel,3*base]=1.;b[sel]=caps[base]
    cones=[clarabel.ZeroConeT(rd),clarabel.NonnegativeConeT(nonnegative)]
    axis=np.arange(3*m);normal=3*np.arange(m)
    mat[rows+axis,axis]=-1.
    mat[rows+normal,normal]=-c
    cones.extend(clarabel.SecondOrderConeT(3) for _ in range(m))
    if fcount:
        u=np.arange(fcount)
        k=3*m+u
        mat[rd+km+basecount+u,k]=-1.
        off=outer+4*u
        mat[off,k]=-np.cos(d[full]);b[off]=caps[full]
        mat[off+1,k]=-1.
        for j in range(3):mat[off+1+j,3*full+j]=-1.
        cones.extend(clarabel.SecondOrderConeT(4) for _ in range(fcount))
    sol=clarabel.DefaultSolver(csc_matrix((nv,nv)),q,csc_matrix(mat),b,cones,parameters(tol)).solve()
    primal=np.asarray(sol.x);du=np.asarray(sol.z)
    f=primal[:3*m].reshape(m,3)
    value=primal[-1]
    residue=max(0.,max(abs(mat[:rd]@primal)),-min(f[:,0]),max(np.linalg.norm(f[:,1:],axis=1)-c*f[:,0]),
                max(capcheck(f,d)-caps))
    coeff=line@du[:rd]
    view=-du[:rd]/coeff
    dist=view@G
    penalty=0.
    if km:
        K,L=limits
        tax=np.maximum(du[rd:rd+km]/coeff,0.)
        dist=dist-tax@K
        penalty=tax@L
        residue=max(residue,max(K@f.ravel()-L))
    # Any virtual twist with line·view = -1 and nonnegative taxes gives an
    # upper bound. Do not rely on the solver's dual objective or lambda values.
    dual=penalty+np.sum(available(dist.reshape(m,3),caps,d,reach))
    dual_error=max(abs(1.+view@line),max(abs(mat.T@du+q)))
    result=np.array([value,dual,residue,dual_error,abs(value-dual),float(sol.iterations),float(str(sol.status)=='Solved'),float(str(sol.status)=='AlmostSolved')])
    if proof:return result,f,view,str(sol.status)
    return result
def solve(*args,**kwargs):
    z=robust(*args,**kwargs)
    if max(z[2:5])>5.e-7 or not np.isfinite(z).all() or z[6:].sum()<1:
        h=robust(*args,**kwargs,tol=3.e-11)
        if max(h[2:5])<max(z[2:5]) or (h[6:].sum()>z[6:].sum() and max(h[2:5])<=1.e-7):z=h
    return z
def analytic_tests():
    rng=np.random.Generator(np.random.Philox(773921))
    n=800
    e=rng.normal(size=(n,3))
    caps=rng.uniform(.15,11.,n)
    d=rng.uniform(0.,.67,n)
    r=.7853981633974483-d
    val=available(e,caps,d,r)
    t=np.linspace(0.,1.,4097)
    y=r[:,None]*t
    q=e[:,0,None]*np.cos(y)+np.linalg.norm(e[:,1:],axis=1,keepdims=True)*np.sin(y)
    empiric=caps*np.maximum(0.,np.max(q/np.cos(np.maximum(0.,y-d[:,None])),axis=1))
    gap=val-empiric
    print('support',min(gap),max(gap))
    assert gap.min()>-2.e-10 and gap.max()<1.e-5
    z=d[:,None]*t
    q=e[:,0,None]*np.cos(z)+np.linalg.norm(e[:,1:],axis=1,keepdims=True)*np.sin(z)
    margin=capcheck(e,d)-np.max(q,axis=1)
    print('cap',min(margin),max(margin))
    assert min(margin)>-1.e-12 and max(margin)<1.e-6
    return dict(n=n,lower_gap=float(gap.min()),max_gap=float(gap.max()),cap=float(margin.max()))
def sanity():
    from new_capacity import current,sc,limits
    d,z=current()
    j=d.query("case=='broad' and tag=='liberal' and family=='near' and strict").index.to_numpy()[::471]
    errs=[]
    for i in j:
        G,c=sc.load_case(z,i)
        L=limits(G,z['joint'][i],z['cap'][i])
        line=DIRECTION['rise']
        regular=sc.solve(G,1.,c,line,limits=L)
        same=solve(G,c,line,0.,L)
        a=solve(G,c,line,5.,L)
        b=solve(G,c,line,10.,L)
        h=solve(G,c,line,[10.]*4+[0.]*2,L)
        phi=np.deg2rad(35.)
        lower=sc.solve(G,np.tan(phi),c*np.cos(phi),line,limits=L)
        upper=sc.solve(G,np.tan(phi),c,line,limits=L)
        errs.append([abs(regular[0]-same[0]),max(a[0]-same[1],b[0]-a[1],b[0]-h[1],h[0]-same[1]),
            max(lower[0]-b[1],b[0]-upper[1]),max(b[2:5])])
    print(len(j),np.max(errs,axis=0))
    assert np.max(errs)<1.e-6
    return dict(n=len(j),sense=np.max(errs,axis=0).tolist())
if __name__=='__main__':analytic_tests();sanity()
