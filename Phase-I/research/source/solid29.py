"""Independent prismatic 3-D displacement FE with rigid load introduction.

Coordinates mm. Wrenches (N, N m, N m, N m, N, N) in order F Mx My T Vx Vy.
A 27-node isoparametric hex uses Q2 in section and Q2 along the shaft.
End effects at z=0 are retained. Only linear elasticity is represented.
"""
from map27 import fixed27, REGIONS
import numpy as np
from numpy.polynomial.legendre import leggauss
import scipy.linalg as la
from scipy.interpolate import CubicSpline
import time,sys
def elasticity(nu=.3,young=1.):
    # Cauchy stress xx,yy,zz,xy,yz,xz. Engineering strain.
    mu=young/(2*(1+nu));lam=2*mu*nu/(1-2*nu)
    D=np.diag([2*mu]*3+[mu]*3);D[:3,:3]+=lam
    return D
def basis1(x):
    q=np.array(x)[:,None]
    return np.hstack((q*(q-1)/2,1-q*q,q*(q+1)/2)),np.hstack((q-.5,-2*q,q+.5))
def grid2(x,y):
    p,dp=basis1(x);q,dq=basis1(y)
    return np.array([np.einsum('ai,bj->abij',a,b).reshape(len(x)*len(y),9)for a,b in ((p,q),(dp,q),(p,dq))])
def radii(loop,o,t):
    z=loop.grid(65536,0)[0]-o
    if np.mean((z.conj()*np.roll(z,-1)).imag)<0:z=z[::-1]
    z=np.r_[z,z[0]]
    th=np.unwrap(np.angle(z))
    assert np.min(np.diff(th))>0
    return CubicSpline(th,abs(z),bc_type='periodic')((t-th[0])%(2*np.pi)+th[0])
def geometry(pair,nt,nr):
    a,b=2*nt,2*nr
    theta=2*np.pi*np.arange(a)/a
    if type(pair[0]) in (float,int):
        ro,ri=pair;o=0j
    else:
        o=pair[0].c[len(pair[0].c)//2]
        ro,ri=(radii(q,o,theta)for q in pair)
    assert np.min(ro-ri)>0
    z=o+np.exp(1j*theta)*np.linspace(ri,ro,b+1).reshape(b+1,-1)
    i=np.arange(0,b,2)[:,None]+np.arange(3)
    j=(np.arange(0,a,2)[:,None]+np.arange(3))%a
    tri=(i[:,None,:,None]*a+j[None,:,None,:]).reshape(nt*nr,9)
    # Flattening order is radial row then azimuth.
    return z.ravel(),tri
def ops(Z,N):
    n,r,t=N
    p=Z@r.T;s=Z@t.T
    det=p.real*s.imag-p.imag*s.real
    assert det.min()>0
    fx=(s.imag[...,None]*r-p.imag[...,None]*t)/det[...,None]
    fy=(p.real[...,None]*t-s.real[...,None]*r)/det[...,None]
    # B_in_plane times u plus B_axis times du/dz.
    B=np.zeros((*det.shape,6,27));E=np.zeros_like(B)
    B[:,:,0,0::3]=B[:,:,3,1::3]=B[:,:,5,2::3]=fx
    B[:,:,1,1::3]=B[:,:,3,0::3]=B[:,:,4,2::3]=fy
    E[:,:,2,2::3]=E[:,:,4,1::3]=E[:,:,5,0::3]=n
    return B,E,det,Z@n.T
def integrate(D,x,con,order=4):
    g,w=leggauss(order)
    B,E,d,z=ops(x[con],grid2(g,g))
    W=d*np.outer(w,w).ravel()
    P=(con[:,:,None]*3+np.arange(3)).reshape(len(con),-1)
    size=len(x)*3
    def form(B,E):
        left=(B.swapaxes(-2,-1)@D)
        block=np.sum((left@E)*W[:,:,None,None],axis=1)
        out=np.zeros((size,size))
        np.add.at(out,(P[:,:,None],P[:,None,:]),block)
        return out
    return form(B,B),form(B,E),form(E,E),dict(area=W.sum(),min_det=d.min(),max_det=d.max(),
         cx=(W*z.real).sum()/W.sum(),cy=(W*z.imag).sum()/W.sum(),Ixx=(W*z.imag**2).sum(),Iyy=(W*z.real**2).sum())
def plate(z):
    R=np.zeros((len(z),3,6))
    R[:,:,:3]=np.eye(3)
    R[:,0,5]=-z.imag;R[:,1,5]=z.real;R[:,2,3]=z.imag;R[:,2,4]=-z.real
    return R.reshape(-1,6)
def end_matrix(span):
    # Translate the desired wrench at the centre into the free-end plate loads.
    P=np.zeros((6,6));P[0,4]=P[1,5]=P[2,0]=1
    P[3,1]=P[4,2]=P[5,3]=1000.
    P[3,5]=span/2;P[4,4]=-span/2
    return P
def backend(gpu=True):
    if gpu:
        import cupy as cp
        import cupyx
        from cupyx.scipy.linalg import solve_triangular
        def solve(m,t):
            with cupyx.errstate(linalg='raise'):
                f=cp.linalg.cholesky(m)
                y=solve_triangular(f,t,lower=True,check_finite=False)
                return solve_triangular(f,y,trans='T',lower=True,check_finite=False)
        return cp,cp.asnumpy,solve
    return np,np.asarray,lambda m,t:la.cho_solve(la.cho_factor(m,check_finite=False),t,check_finite=False)
def block29(pair,nt,nr,h,levels,D,gpu=True):
    """Condense an identical stack via reflection and repeated doubling.
    If Z reflects axial displacement, K=[[A,B],[B.T,Z A Z]], B.T=Z B Z.
    The eliminated layer equals F u_left + Z F Z u_right.
    K is never regularized, boundary conditions are imposed at the plates.
    """
    t0=time.perf_counter();xp,host,solve=backend(gpu)
    z,con=geometry(pair,nt,nr)
    m=3*len(z)
    a,b,c,geo=integrate(D,z,con)
    a=xp.asarray(a);b=xp.asarray(b);c=xp.asarray(c)
    g,w=leggauss(3);N,P=basis1(g)
    H=N.T@(w[:,None]*N)*(h*.5)
    L=N.T@(w[:,None]*P)
    W=P.T@(w[:,None]*P)*(2/h)
    R=xp.asarray(plate(z))
    signs=xp.asarray(np.tile([1.,1.,-1.],len(z)))
    def flip(y):return signs[:,None]*y*signs
    def pairK(i,j):return H[i,j]*a+L[i,j]*b+L[j,i]*b.T+W[i,j]*c
    A=pairK(0,0);B=pairK(0,2);E=pairK(0,1);M=pairK(1,1)
    del a,b,c
    stack=[];stats=[];results={}
    for step in range(max(levels)+1):
        F=-solve(M,E.T.copy())
        # Check columns from both ends and the interior of the retained block.
        k=xp.asarray(np.linspace(0,m-1,min(14,m),dtype=int))
        err=float(xp.max(xp.abs(M@F[:,k]+E.T[:,k]))/xp.max(xp.abs(E)))
        assert err<1e-9
        A=A+E@F
        G=flip(F)
        if step==0:B=B+E@G
        else:B=E@G
        sym=float(xp.maximum(xp.max(xp.abs(A-A.T)),xp.max(xp.abs(B-flip(B.T))))/xp.max(xp.abs(A)))
        assert sym<1.e-8
        A=(A+A.T)*.5;B=(B+flip(B.T))*.5
        stack.append(F)
        stats.append((err,sym))
        if step in levels:
            assert step>=1
            K=host(R.T@flip(A)@R)
            middle=G@R
            # Recover displacements of the near-centre element layers from both sides.
            l=xp.zeros_like(R);r=R
            for lower in stack[:-1][::-1]:
                rev=flip(lower)
                l=lower@l+rev@middle
                r=lower@middle+rev@r
                del rev
            # 'l' and 'r' are element midpoints at +/- h/2. The adjacent
            # element endpoint layers needed for the one-sided derivatives
            # are also obtained from the same condensation tree.
            left=xp.zeros_like(R);right=R
            for lower in stack[1:-1][::-1]:
                rev=flip(lower)
                left=lower@left+rev@middle
                right=lower@middle+rev@right
                del rev
            dm=(left-4*l+3*middle)/h
            dp=(-3*middle+4*r-right)/h
            data=dict(z=z,con=con,K=K,u=host(middle),dm=host(dm),dp=host(dp),D=D,geometry=geo,
                      solve_error=max(q[0]for q in stats),symmetry=max(q[1]for q in stats),span=2**step*h,
                      cells=len(con)*2**step,dofs=m*(2*2**step+1),m=m,wall_s=time.perf_counter()-t0)
            results[step]=data
        E=B
        M=A+flip(A)
        del G
    return results
def sample29(q,cap,loc,side=0):
    z=q['z'];con=q['con'];D=q['D']
    U=q['u']@cap
    V=(q['dm']*(.5-.5*side)+q['dp']*(.5+.5*side))@cap
    ue=U.reshape(-1,3,6)[con].reshape(len(con),27,6)
    ve=V.reshape(-1,3,6)[con].reshape(len(con),27,6)
    B,E,d,x=ops(z[con],grid2(*loc))
    stress=D@(B@ue[:,None]+E@ve[:,None])
    return x.ravel(),stress.reshape(-1,6,6),d
def center29(qs):
    K=sum(q['K']for q in qs);span=qs[0]['span']
    p=end_matrix(span)
    assert all(span==q['span'] for q in qs)
    U=la.solve(K,p,assume_a='pos')
    err=np.max(abs(K@U-p))
    assert err<1.e-5 and np.linalg.eigvalsh(K)[0]>0
    # Scaled columns. A unit here means kN or kN m for the internal balance check.
    check=np.diag([1.e3,1.e3,1.e3,1.e3,1.e3,1.e3])
    g,w=leggauss(5)
    mats=[]
    for q in qs:
        z,v,d=sample29(q,U@check,(g,g))
        W=(d*np.outer(w,w).ravel()).ravel()
        f=v[:,2];s=v[:,4];r=v[:,5]
        mats.append(np.array([W@f,(W*z.imag)@f,(-W*z.real)@f,(W*z.real)@s-(W*z.imag)@r,W@r,W@s])/
                        np.array([1.e3,1.e6,1.e6,1.e6,1.e3,1.e3])[:,None])
    return U,np.stack(mats),err
def Mises():
    # Five orthogonal deviatoric coordinates squared sum to von Mises squared.
    R=np.zeros((5,6));R[0,:2]=[np.sqrt(.75),-np.sqrt(.75)]
    R[1,:3]=[.5,.5,-1];R[2:,3:]=np.eye(3)*np.sqrt(3)
    return R
def tests(nt=24,nr=2,gpu=False):
    D=elasticity();z=block29((100.,70.),nt,nr,1100/32,[4,5,6,7],D,gpu)
    A=np.pi*(100**2-70**2);J=np.pi*.5*(100**4-70**4)
    for i,q in z.items():
        c,m,err=center29([q])
        x,s,d=sample29(q,c,(np.linspace(-1,1,5),np.linspace(-1,1,5)))
        vals=np.linalg.norm(Mises()@s,axis=1).max(0)
        print(i,q['m'],'wall %.2f'%q['wall_s'],'balance %.3g'%np.max(abs(m[0]-np.eye(6))),
              'axial %.8f bend %.8f %.8f twist %.8f shear %.5f'%(vals[0]*A,vals[1]*J/2e5,vals[2]*J/2e5,vals[3]*J/1e5/np.sqrt(3),vals[4]*A/np.sqrt(3.)),
              'solver',q['solve_error'],q['symmetry'],flush=True)
if __name__=='__main__':
    tests(int(sys.argv[1])if len(sys.argv)>1 else 24,int(sys.argv[2])if len(sys.argv)>2 else 2,'--gpu'in sys.argv)
