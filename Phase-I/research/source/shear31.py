"""Shape derivative of the free flexure field, including zero resultant torque.

For a tangential field h=e+grad(w), with Laplace(w)=0, write tau=h dot t.
V and U are the normal and tangential boundary motions. The differentiated
harmonic potential has normal derivative d_s(V*tau)-V*div(h)-n dot e'.
Then material tau' = d_s(w') + e' dot t + V*(curl h-k*tau) + U*d_s(tau).
All coefficients and changes in the component centroid and inertia are included.
"""
from sweep27 import *
from family22 import *
def rim31(Z,dZ,d,dd,ns,A,nu):
    N=len(Z);u=np.arange(N)
    D,H,C,nn=blocks22(tuple(ns))
    speed=abs(d);t=d/speed;n=-1j*t;wt=speed/nn
    curv=cross(d,dd)/speed**3
    w=wt*2*np.pi
    r=Z[:,None]-Z
    r2=r.real**2+r.imag**2;r2[u,u]=1.
    kernel=r/r2
    g=dot(t[:,None],kernel)
    a=dot(n[:,None],kernel)
    a[u,u]=curv*.5;g[u,u]=.5*dot(t,dd)/speed**2
    G=(g-C/speed[:,None])*wt + (.5/speed[:,None])*H*speed
    M=np.empty((N+1,N+1),order='F')
    M[:N,:N]=a*wt;M[u,u]-=.5
    M[-1,:N]=wt/wt.sum();M[:N,-1]=1;M[-1,-1]=0
    factor=lu_factor(M,overwrite_a=True,check_finite=False)
    def tangent(b):
        y=np.empty((N+1,b.shape[1]),order='F')
        y[:N]=b;y[-1]=0.
        return G@lu_solve(factor,y,overwrite_b=True,check_finite=False)[:N]
    V=dot(n[:,None],dZ);U=dot(t[:,None],dZ)
    norm=V*w[:,None]
    assert abs(norm.sum(axis=0)).max()<1e-5
    center=(Z@(cross(Z,d)*(2*np.pi/nn)))/(3*A)
    dc=Z@norm/A
    z=Z-center;dz=dZ-dc
    X=xy(z)
    cone=cross(z,d)
    I=X.T@(X*(cone*(.5*np.pi/nn))[:,None])
    inv=np.linalg.inv(I)
    DI=np.einsum('ni,nj,nk->ijk',X,X,norm,optimize=True)
    dl=-np.einsum('ij,jkn,kl->iln',inv,DI,inv,optimize=True)
    # Derivative in the fixed plane uses -dc. Material derivative uses dz.
    cinv=inv[0]-1j*inv[1]
    grid=np.column_stack([-inv[0,i]*z.real**2-1j*inv[1,i]*z.imag**2-.5*nu*cinv[i]*z*z for i in (0,1)])/(2*(1+nu))
    tau=dot(t[:,None],grid)+tangent(-dot(n[:,None],grid))
    scale=2*np.pi/nn
    dtheta=D@dZ.real+1j*(D@dZ.imag)
    dv=dot(t[:,None],dtheta)
    dcone=cross(dz,d[:,None])+cross(z[:,None],dtheta)
    dist=abs(z)**2;dr=2*dot(z[:,None],dz)
    outputs=[]
    for i in range(2):
        a,b=inv[:,i];da,db=dl[:,i]
        div=-a*z.real-b*z.imag
        curl=nu/(1+nu)*(b*z.real-a*z.imag)
        dcurl=nu/(1+nu)*(z.real[:,None]*db-z.imag[:,None]*da+b*dz.real-a*dz.imag)
        ep=(-(z.real**2)[:,None]*da-1j*(z.imag**2)[:,None]*db
             +2*a*z.real[:,None]*dc.real+2j*b*z.imag[:,None]*dc.imag
             -.5*nu*((z*z)[:,None]*(da-1j*db)-2*(a-1j*b)*z[:,None]*dc))/(2.*(1.+nu))
        v=tau[:,i]
        rhs=(D@(V*v[:,None]))/speed[:,None]-V*div[:,None]-dot(n[:,None],ep)
        shear=tangent(rhs)
        Dt=shear+dot(t[:,None],ep)+(curl-curv*v)[:,None]*V+((D@v)/speed)[:,None]*U
        # Torque in N mm per N. Green identity using homogeneous cubic r² curl.
        term=v*speed-curl*cone/5.
        Dt0=Dt*speed[:,None]+v[:,None]*dv-(dcurl*cone[:,None]+curl[:,None]*dcone)/5.
        T=.5*(scale*dist)@term
        DT=.5*((scale*term)@dr+(scale*dist)@Dt0)
        outputs.append((v,Dt,T,DT))
    h,dh,q,dq=(np.stack(a,axis=0)for a in zip(*outputs))
    return h,dh,q+np.array([-center.imag,center.real]),dq+np.stack([-dc.imag,dc.real])
def force31(F,a,nu=.3):
    B=a['B'];DB=a['DB']
    tau=a['g']*.001
    Dtau=a['Dg']*.001
    parts=[];M=np.zeros(2);DM=np.zeros((2,F.m))
    for area,ns,sl in zip(F.a,F.n,F.slices):
        p=slice(sl[0].start,sl[-1].stop)
        h,dh,q,dq=rim31(a['z'][p],a['Dz'][p],a['d'][p],a['dd'][p],ns,area,nu)
        alpha=area/F.A
        parts.append((alpha*h,alpha*dh));M+=alpha*q;DM+=alpha*dq
    H=np.hstack([e[0] for e in parts])*1000-M[:,None]*tau
    DH=np.concatenate([e[1]for e in parts],axis=1)*1000-M[:,None,None]*Dtau-DM[:,None,:]*tau[None,:,None]
    return np.vstack([a['g'],H]).T,np.concatenate([a['Dg'][:,None,:],DH.transpose(1,0,2)],axis=1)
def test31(j,kg,kind=2,density=1):
    F=custom(j,kind,kg,density)
    cap=1.6 if j==5 else 1.2
    row=next(q for q in csvin('27_frontier.csv')if int(q['j'])==j and int(q['kg'])==kg and float(q['cap'])==cap)
    f=custom(j,int(row['kind']),kg)
    x=transfer(f,F,np.array(jread(TR/(row['id']+'.json'))['info']['x']))
    t=time.perf_counter()
    v,h=force31(F,F.evaluate(x))
    rng=np.random.default_rng(310120+j)
    err=[]
    for k in range(4):
        dp=rng.normal(size=F.m);dp/=np.linalg.norm(dp)
        delta=1e-4
        high=force31(F,F.evaluate(x+dp*delta))[0]
        low=force31(F,F.evaluate(x-dp*delta))[0]
        fd=(high-low)/(2*delta)
        err.append(np.max(abs(fd-h@dp),axis=0)/np.max(abs(fd),axis=0))
    out=np.max(err,axis=0)
    print(j,kg,kind,'derivatives',out,'time',1000*(time.perf_counter()-t)/9,flush=True)
    return dict(j=j,kg=kg,kind=kind,density=density,T=out[0],Vx=out[1],Vy=out[2])
if __name__=='__main__':
    rows=[test31(j,kg,k)for j,kg,k in itertools.product((5,3),(0,38),(2,3))]
    rows+=[test31(j,kg,3,2) for j,kg in itertools.product((5,3),(0,38))]
    csvout('31_derivatives.csv',rows)
