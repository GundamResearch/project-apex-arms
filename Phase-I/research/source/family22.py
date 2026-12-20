"""Constant-area smooth hollow shafts and analytic shape derivatives.

Each wall is a pair of low-order radial Fourier curves. Each connected
component retains its *own* reference material area. The common centroid is
restored by translation. No added area can be hidden in a shifted cavity.
"""
from lift22 import *
from scipy.linalg import lu_solve,lu_factor,block_diag

@lru_cache(None)
def diffmat(n):
    k=np.fft.fftfreq(n,1./n)
    if n%2==0:k[n//2]=0
    shift=np.ones(n,complex)
    D=np.fft.ifft(shift*1j*k).real
    H=np.fft.ifft(shift*(-1j)*np.sign(k)).real
    idx=np.subtract.outer(np.arange(n),np.arange(n))%n
    c=np.zeros(n);c[1:]=.5/np.tan(np.pi*np.arange(1,n)/n)
    return D[idx],H[idx],c[idx]
@lru_cache(None)
def blocks22(ns):
    rows=[diffmat(n) for n in ns]
    return block_diag(*(x[0]for x in rows)),block_diag(*(x[1]for x in rows)),block_diag(*(x[2]for x in rows)),np.repeat(ns,ns)
@lru_cache(None)
def radial(n,K,sign):
    u=sign*2*np.pi*np.arange(n)/n
    f=np.exp(1j*u)
    k=np.arange(1,K+1)
    A=np.exp(1j*np.outer(u,k))
    return f,np.concatenate([A.real,A.imag],axis=1)
def harm(z,K):
    c=np.fft.fft(z)/len(z)
    return c[np.arange(-K,K+1)]
def solve_deriv(z,Dz,d,dd,ns,need=True):
    """At deformed boundaries V n + U t, a shape derivative w' of the
    potential satisfies Laplace(w')=0, partial_n w'=d_s(V * shear).
    Material derivative of shear = d_s w' + (2-kappa*shear)V + U d_s(shear).
    J' follows from stationarity of warping energy. All columns reuse one LU.
    """
    N=len(z);u=np.arange(N)
    D,H,C,nn=blocks22(tuple(ns))
    speed=abs(d);t=d/speed;n=-1j*t;wt=speed/nn;curv=cross(d,dd)/speed**3
    delta=z[:,None]-z
    r2=delta.real**2+delta.imag**2
    r2[u,u]=1.
    kernel=delta/r2
    g=dot(t[:,None],kernel)
    a=dot(n[:,None],kernel)
    a[u,u]=curv*.5
    g[u,u]=.5*dot(t,dd)/speed**2
    # Tangent integral, including the analytic Fourier Hilbert correction.
    G=(g-C/speed[:,None])*wt + (.5/speed[:,None])*H*speed
    A=np.empty((N+1,N+1),order='F')
    A[:N,:N]=a*wt
    A[u,u]-=.5
    A[-1,:N]=wt/wt.sum()
    A[:N,-1]=1;A[-1,-1]=0
    fact=lu_factor(A,overwrite_a=True,check_finite=False)
    q=lu_solve(fact,np.r_[-dot(n,1j*z),0.],check_finite=False)
    shear=G@q[:N]+dot(t,1j*z)
    ds=2*np.pi*wt
    r=abs(z)**2
    J=ds@(r*(.5*shear-.25*dot(n,z)))
    if not need:return shear,J
    V=dot(n[:,None],Dz)
    U=dot(t[:,None],Dz)
    Y=np.empty((N+1,Dz.shape[1]),order='F')
    Y[:N]=D@(shear[:,None]*V)/speed[:,None]
    Y[-1]=0.
    qp=lu_solve(fact,Y,overwrite_b=True,check_finite=False)
    Dt=G@qp[:N]+(2-curv*shear)[:,None]*V+((D@shear)/speed)[:,None]*U
    Dj=(ds*shear**2)@V
    return shear,J,Dt,Dj

class Fouriers:
    def __init__(self,j,orders=None,counts=None):
        self.j=int(j);self.A=AREAS[j]
        self.a=[22050.]if j==5 else[15900.,6725.]
        self.o=orders or ([(8,6)]if j==5 else[(8,6),(5,4)])
        self.n=counts or ([(120,88)]if j==5 else[(120,88),(80,64)])
        self.m=2*(len(self.a)-1)+sum(1+2*(k+l)for k,l in self.o)
        self.centers=[np.round(props(pair)[1],6)for pair in sections('S',j,5.)]
        self.layout=[]
        self.v=2*(len(self.a)-1);i=self.v
        for k,l in self.o:
            self.layout.append((i,slice(i+1,i+1+2*k),slice(i+1+2*k,i+1+2*k+2*l)))
            i+=1+2*k+2*l
        self.slices=[];s=0
        for ns in self.n:
            group=[]
            for n in ns:group.append(slice(s,s+n));s+=n
            self.slices.append(group)
        self.N=s
        self.exts=np.concatenate([np.arange(s[0].start,s[0].stop)for s in self.slices])
        self.D=block_diag(*(diffmat(n)[0]for ns in self.n for n in ns))
        self.weights=np.concatenate([np.full(n,2*np.pi/n)for ns in self.n for n in ns])
        self.E=np.eye(self.m)
        lo=np.full(self.m,-22.);hi=-lo
        if self.v:lo[:2]=-34.;hi[:2]=34.
        self.norm=np.ones(self.m)*5.
        for b,(i,o,q)in enumerate(self.layout):
            low,high=(48.,97.) if j==5 else ((38.,86.)if b==0 else(9.,48.))
            lo[i]=low;hi[i]=high;self.norm[i]=10.
            for blk,k in zip([o,q],self.o[b]):
                hi[blk]=np.tile(np.minimum(30.,(60. if b==0 else 38.)/np.arange(1,k+1)**1.33),2)
                lo[blk]=-hi[blk];self.norm[blk]=np.tile(np.minimum(8.,17./np.arange(1,k+1)**1.37),2)
        if self.v:self.norm[:2]=10.
        self.low=lo;self.high=hi
    def initial(self,shape='ellipse'):
        x=np.zeros(self.m)
        for b,(i,o,q)in enumerate(self.layout):
            if self.j==5:ro,ri,phi=116.,78.,36.
            elif b==0:ro,ri,phi=104.,73.,-27.
            else:ro,ri,phi=57.,32.,-65.
            x[i]=ri
            for blk,k,mag in zip([o,q],self.o[b],[ro,ri]):
                t=np.deg2rad(phi*2)
                delta=0. if shape=='circle' else mag*(.054 if self.j==5 else(.173 if b==0 else .045))
                x[blk.start+1]=delta*np.cos(t)
                x[blk.start+k+1]=delta*np.sin(t)
        return x
    def params(self,x):
        # z=centre+exp(i u) R(u). A0=pi*(R0^2+.5*sum ai^2).
        for b,(i,o,q)in enumerate(self.layout):
            c0=self.centers[b];dc=np.zeros(self.m,dtype=complex)
            if b:
                c0+=x[0]+1j*x[1]
                dc[0]=1;dc[1]=1j
            g=x[i]**2+self.a[b]/np.pi+.5*(x[q]@x[q]-x[o]@x[o])
            assert g>0
            ar=math.sqrt(g)
            dar=(x[i]*self.E[i]+.5*x[q]@self.E[q]-.5*x[o]@self.E[o])/ar
            yield c0,dc,[(ar,dar,o),(x[i],self.E[i],q)]
    def geometry(self,x):
        Z=[];DZ=[];RR=[];DR=[]
        for b,(center,dc,pairs)in enumerate(self.params(x)):
            for t,(r0,dr,blk)in enumerate(pairs):
                n=self.n[b][t]
                unit,F=radial(n,self.o[b][t],1-2*t)
                R=r0+F@x[blk]
                DRD=np.broadcast_to(dr,(n,self.m)).copy();DRD[:,blk]+=F
                Z.append(center+unit*R);DZ.append(dc+unit[:,None]*DRD)
                RR.append(R);DR.append(DRD)
        z=np.concatenate(Z);dz=np.vstack(DZ)
        D=self.D
        d=D@z.real+1j*(D@z.imag)
        dd=D@d.real+1j*(D@d.imag)
        Q=self.weights*cross(z,d)
        assert abs(.5*Q.sum()-self.A)<1e-5
        c=(Q@z)/(3*self.A)
        dc=(z*self.weights)@cross(dz,d[:,None])/self.A
        return z-c,dz-dc,d,dd,np.concatenate(RR),np.vstack(DR)
    def curves(self,x):
        z=self.geometry(x)[0]
        sec=[]
        for angles,slots in zip(self.o,self.slices):
            pair=[]
            for k,s in zip(angles,slots):
                c=harm(z[s],k+1)
                d=deriv(z[s])
                pair.append(Curve(c,2*np.pi*abs(d).max()))
            sec.append(pair)
        A,c,I=props(flat(sec))
        assert abs(c)<1.e-8 and abs(A-self.A)<1.e-6
        return sec
    def evaluate(self,x):
        z,Dz,d,dd,R,DR=self.geometry(x)
        w=self.weights
        X=np.column_stack([z.imag,-z.real])
        DX=np.stack([Dz.imag,-Dz.real],axis=1)
        a=cross(z,d)*w/4.
        I=(X.T*a)@X
        V=cross(Dz,d[:,None])*w[:,None]
        DI=np.einsum('ki,kj,kl->ijl',X,X,V,optimize=True)
        inv=np.linalg.inv(I)
        p=X@inv*1.e6
        dp=DX-np.einsum('ki,ijl->kjl',p*1.e-6,DI,optimize=True)
        dp=np.einsum('ij,kjl->kil',inv*1.e6,dp,optimize=True)
        J=0.;DJ=np.zeros(self.m)
        shear=[];Dt=[]
        for ns,sl in zip(self.n,self.slices):
            u=slice(sl[0].start,sl[-1].stop)
            t,Ji,Dtau,der=solve_deriv(z[u],Dz[u],d[u],dd[u],ns)
            shear.append(t);Dt.append(Dtau);J+=Ji;DJ+=der
        g=np.concatenate(shear)*1.e6/J
        Dg=(np.vstack(Dt)*1.e6-g[:,None]*DJ)/J
        B=np.column_stack([p,g*g]);DB=np.concatenate([dp,(2*g[:,None]*Dg)[:,None,:]],axis=1)
        return dict(z=z,d=d,dd=dd,Dz=Dz,R=R,DR=DR,J=J,DJ=DJ,I=I,p=p,dp=dp,g=g,Dg=Dg,B=B,DB=DB)

def gradient_test(F,x,seed=41):
    h=1.e-4
    run=F.evaluate
    a=run(x);rng=np.random.default_rng(seed)
    err={}
    for _ in range(4):
        u=rng.normal(size=len(x));u/=np.linalg.norm(u)
        lo=run(x-h*u);hi=run(x+h*u)
        for key in ['z','J','p','g','B']:
            g=a['D'+key if key!='p'else'dp']@u
            real=(hi[key]-lo[key])/(2*h)
            err[key]=max(err.get(key,0.),np.max(abs(real-g))/np.max(abs(real)))
    return err
if __name__=='__main__':
    for j in REGIONS:
        F=Fouriers(j);x=F.initial()
        t0=time.perf_counter()
        a=F.evaluate(x);H=target(j)
        worst=hullvalues(a['B'],H)[0].max()
        print(j,F.m,F.N,round(a['J']*1e-6,4),round(worst,5),ratio_fast(a['B'],H),H.shape)
        print('gradient relative',gradient_test(F,x))
        d=solve_all(F.curves(x),.85)
        print('independent forward J',d['J']/a['J']-1)
        t0=time.perf_counter()
        for _ in range(100):a=F.evaluate(x)
        print('milliseconds per evaluation',10.*(time.perf_counter()-t0))
