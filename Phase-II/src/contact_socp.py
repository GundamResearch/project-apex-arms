"""Independent 3-D circular Coulomb solves in local normal and tangent coordinates."""
import numpy as np,clarabel
from scipy.sparse import csc_matrix
from functools import lru_cache
from time import perf_counter
def direction(values):
    x=np.asarray(values,'d')
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
def wrench(v,at=None):
    u=direction(v)
    return np.r_[u,np.zeros(3) if at is None else np.cross(at,u)]
DIRECTION=dict(axial=wrench([1.,0.,-.35]),fore=wrench([1.,0.,0.]),
    side=wrench([0.,1.,0.]),rise=wrench([0.,0.,1.]),dive=wrench([0.,0.,-1.]),
    reverse=wrench([-1.,0.,.35]),twist=wrench([1.,0.,-.35],[0.,.45,0.]))
def reflect(a):return np.stack([a,a*[1.,-1.,1.]],1).reshape(-1,3)
def basis(r,n):
    ref=np.eye(3)[np.argmin(abs(n),axis=1)]
    t=direction(np.cross(n,ref))
    u=np.cross(n,t)
    orient=np.stack([n,t,u],1)
    return np.c_[orient.reshape(-1,3),np.cross(r[:,None],orient).reshape(-1,3)].T
@lru_cache(maxsize=8)
def parameters(tol):
    s=clarabel.DefaultSettings()
    s.verbose=False;s.max_threads=1;s.direct_solve_method='qdldl';s.max_iter=145
    s.tol_feas=s.tol_gap_abs=s.tol_gap_rel=tol
    s.reduced_tol_feas=s.reduced_tol_gap_abs=s.reduced_tol_gap_rel=1.e-7
    return s
def frame(G,coef,caps=None,rule=None,tol=2.e-9,limits=None):
    # Infinite capacity tests a normalized strict interior load. No cap limits enter.
    finite=caps is not None
    m=G.shape[1]//3
    nv=3*m+1
    q=np.zeros(nv);q[-1]=-1.
    rdim=G.shape[0]
    km=0 if limits is None else len(limits[1])
    assert finite or not km
    rows=rdim+(m+km if finite else 1)
    mat=np.zeros((rows+3*m,nv));b=np.zeros(len(mat))
    mat[:rdim,:-1]=G
    u=np.arange(m);normal=3*u
    cones=[]
    if finite:
        mat[:rdim,-1]=rule
        mat[rdim+u,normal]=1.
        b[rdim:rdim+m]=caps
        if km:
            mat[rdim+m:rows,:-1],b[rdim+m:rows]=limits
        cones=[clarabel.ZeroConeT(rdim),clarabel.NonnegativeConeT(m+km)]
    else:
        mat[rdim,normal]=1.
        b[rdim]=1.
        mat[rows+normal,-1]=1.
        cones=[clarabel.ZeroConeT(rows)]
    edge=np.arange(3*m)
    mat[rows+edge,edge]=-1.
    mat[rows+normal,normal]=-coef
    cones.extend(clarabel.SecondOrderConeT(3) for _ in u)
    data=(csc_matrix((nv,nv)),q,csc_matrix(mat),b,cones,parameters(tol))
    sol=clarabel.DefaultSolver(*data).solve()
    x=np.array(sol.x);zz=np.array(sol.z)
    lag=(mat.T@zz)+q
    eq=mat[:(rdim if finite else rows)]@x-b[:(rdim if finite else rows)]
    forces=x[:-1].reshape(m,3);fn=forces[:,0];ft=np.linalg.norm(forces[:,1:],axis=1)
    objective=x[-1]
    residue=max(0.,abs(eq).max(),np.max(ft-coef*fn+(0. if finite else objective)))
    dc=zz[rows:].reshape(m,3)
    dual_res=max(0.,abs(lag).max(),np.max(np.linalg.norm(dc[:,1:],axis=1)-dc[:,0]))
    if finite:
        residue=max(residue,np.max(fn-caps),-np.min(fn))
        dual_res=max(dual_res,-np.min(zz[rdim:rows]))
        coeff=rule@zz[:rdim]
        view=-zz[:rdim]/coeff
        e=view@G
        penalty=0.
        if km:
            K,L=limits
            residue=max(residue,np.max(K@x[:-1]-L))
            tax=np.maximum(0.,zz[rdim+m:rows]/coeff)
            e-=tax@K
            penalty=float(tax@L)
        e=e.reshape(m,3)
        up=penalty+caps@np.maximum(0.,e[:,0]+coef*np.linalg.norm(e[:,1:],axis=1))
        gap=abs(up-objective)
    else:
        view=zz[:rdim]
        up=zz[rdim]
        gap=abs(up-objective)
    info=np.array([objective,up,residue,dual_res,gap,float(sol.iterations),
       float(str(sol.status)=='Solved'),float(str(sol.status)=='AlmostSolved')])
    return info,x,view,str(sol.status)
def solve(G,coef,caps=None,rule=None,proof=False,limits=None):
    a=frame(G,coef,caps,rule,limits=limits)
    if np.max(a[0][2:5])>1.e-6 or not np.isfinite(a[0]).all():
        b=frame(G,coef,caps,rule,tol=3.e-11,limits=limits)
        if np.max(a[0][2:5])>np.max(b[0][2:5]):a=b
    if proof:return a
    return a[0]
def load_case(x,j,i=3,mirror=True):
    r=x['coordinates'][j,:i];n=x['inward'][j,:i]
    J,H,W=x['caps'][j]
    if mirror:r,n=reflect(r),reflect(n)
    else:
        from occlusion import HIT,split
        from mouth_panel import DENSE
        _,tips,_,_=split(DENSE)
        gate=x['guard'][j]
        signs=np.sign([HIT[int(gate[1]),1],tips[int(gate[4]),1]])
        r,n=r.copy(),n.copy()
        r[:2,1]*=signs;n[:2,1]*=signs
        if i==3:r=np.vstack((r,r[2]*[1,-1,1]));n=np.vstack((n,n[2]*[1,-1,1]))
    caps=np.r_[np.repeat(J/(2 if mirror else 1),4 if mirror else 2),np.repeat(H/2,2 if i==3 else 0)]/W
    return basis(r,n),caps
if __name__=='__main__':
    from friction import solve as threshold,analytic,mu_from_sine,database
    d,x=database()
    ideal=analytic(x['coordinates'],x['inward'])
    both=threshold(x['coordinates'],x['inward'])[:,1]
    start=perf_counter()
    for n,levels in ((2,ideal),(3,both)):
        vr=[];fe=[]
        for j in range(0,len(d),131):
            G,cap=load_case(x,j,n)
            mu=mu_from_sine(levels[j])
            for amount in (mu*.998,mu,mu*1.002):
                vr.append(solve(G,amount))
            for scale in (.5,1.,2.):fe.append(solve(G,scale,cap,DIRECTION['axial']))
        r=np.asarray(vr)
        print(n,len(r),'signs',r[::3,0].max(),abs(r[1::3,0]).max(),r[2::3,0].min(),'residue',r[:,2:5].max(0))
        f=np.array(fe);print('capacity',np.quantile(f[:,0],[0,.25,.5,.75,1.]),f[:,2:5].max(0),f[:,6:].sum(0),perf_counter()-start)
