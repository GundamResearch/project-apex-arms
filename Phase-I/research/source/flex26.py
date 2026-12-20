"""An exploratory six-component readout: transverse shear in addition to F,M,T.

Use the homogeneous Saint-Venant flexure solution separately on each connected
component. Treat force sharing between the two parts of the shank as an input.
The bending stress remains affine across the combined section. This separated
component load-transfer closure is a sensitivity model, not a 3-D solution of
tibia-fibula coupling or a measurement of how dinosaurs transmitted force.
"""
from freeze25 import *
from numpy.polynomial.legendre import leggauss
def differential(q,k,n):
    return np.fft.ifft(q*(1j*k)**n,axis=-1)
class Flex:
    def __init__(self,pair,r,nu,n):
        self.r=r;self.logr=np.log(r);self.nu=nu;self.n=n
        A,c,I=props(pair);self.area=A;self.c=c;self.I=I
        a,b=ccw(pair);K=a.k[-1]
        assert n>6*K
        self.k=np.fft.fftfreq(n,d=1./n)
        self.m=abs(self.k)
        self.S=np.zeros(n,complex)
        self.S[0]=a.c[K]-c
        self.S[1:K+1]=a.c[K+1:];self.S[-K:]=b.c[:K]
        self.positive=np.maximum(self.k,0.);self.negative=np.maximum(-self.k,0.)
        z,u=self.coordinates(np.array([0.,self.logr]))
        self.z=z;self.u=u
        # local first-force derivative vector per N in x and y (x²,xy,y²).
        self.L=np.linalg.inv(np.array([[I[1],I[2]],[I[2],I[0]]]))
        raw=self.particular(z)
        g=-dot(raw,u[None,:,:])
        # Force and torque are defined at the centroid of the entire section.
        # For Psi use the harmonic correction to the cubic particular solution.
        mid=np.fft.fft(g,axis=-1)/n
        assert np.max(abs(mid[:,0,0]-mid[:,1,0]))<1.e-10
        rpow=np.exp(self.logr*self.m);den=1.-rpow**2;den[0]=1.
        cth=(1+rpow**2)/den;csh=2*rpow/den
        q=np.maximum(1.,self.m)
        f0=(cth*mid[:,0]-csh*mid[:,1])/q
        f1=(csh*mid[:,0]-cth*mid[:,1])/q
        f0[:,0]=0;f1[:,0]=0
        # Third row is the anti-analytic-part correction to the torsion potential.
        rr=np.fft.fft(-.5*abs(z)**2,axis=-1)/n
        f0=np.vstack((f0,rr[0]));f1=np.vstack((f1,rr[1]))
        f0[:,0]=0;f1[:,0]=0
        self.mean=np.r_[mid[:,0,0].real,0.]
        self.h0=(f0-rpow*f1)/den
        self.h1=(f1-rpow*f0)/den
        t,d,V=self.fields(np.array([0.,self.logr]))
        self.face_error=max(abs(dot(w,u/abs(u))).max()/abs(w).max()for w in V)
        # Torque of the no-twist flexural field follows by applying Green's
        # identity to |r|² v / 2 and subtracting the curl term (cubic integral).
        def diff(a):return (a[0]-a[1]).mean()
        self.moments=np.empty(2)
        for i in range(2):
            x,y=self.L[:,i]
            curl=nu/(1+nu)*(z.real*y-z.imag*x)
            q1=np.pi*diff(abs(z)**2*dot(V[i],1j*u))
            q2=np.pi/5*diff(abs(z)**2*curl*dot(z,u))
            self.moments[i]=q1-q2
        self.J=np.pi*diff(abs(z)**2*dot(V[2],1j*u))-sum(I[:2])
        assert self.J>0 and self.face_error<1.e-7
    def coordinates(self,logr):
        u=logr[:,None]
        Z=self.S*np.exp(u*self.positive+(u-self.logr)*(-self.negative))
        return np.fft.ifft(Z,axis=1)*self.n,np.fft.ifft(self.k*Z,axis=1)*self.n
    def particular(self,z):
        x=z.real;y=z.imag;a,b=self.L[:,:,None,None]
        # alpha,beta columns correspond to V=(1,0),(0,1)
        r=x*x-y*y;w=2*x*y
        return -a*x*x-1j*b*y*y-.5*self.nu*((a*r+b*w)+1j*(a*w-b*r))
    def fields(self,logr):
        z,u=self.coordinates(logr)
        U=logr[:,None]
        X=self.h0[:,None,:]*np.exp(self.m*U)
        Y=self.h1[:,None,:]*np.exp(self.m*(self.logr-U))
        du=np.fft.ifft(self.m*(X-Y),axis=2).real*self.n+self.mean[:,None,None]
        dt=np.fft.ifft(1j*self.k*(X+Y),axis=2).real*self.n
        grad=(du+1j*dt)/np.conj(u)
        flex=(self.particular(z)+grad[:2])/(2.*(1.+self.nu))
        twist=1j*(z+grad[2])
        return z,u,np.concatenate([flex,twist[None,:,:]])
    def balance(self,order=40):
        x,w=leggauss(order)
        z,u,V=self.fields((x+1)*self.logr*.5)
        W=abs(u)**2*w[:,None]*(-np.pi*self.logr/self.n)
        force=(V*W).sum(axis=(1,2))
        tor=(cross(z,V)*W).sum(axis=(1,2))
        energy=(abs(V[2])**2*W).sum()
        return dict(area=abs(W.sum()/self.area-1.),force=abs(force[:2]-[1.,1j]).max(),
            twist_force=abs(force[2])/(self.area**1.5),
            flex_mm=abs(tor[:2]-self.moments).max(),twist=abs(tor[2]/self.J-1.),
            energy=abs(energy/self.J-1.),face=self.face_error,order=order)
class Six:
    def __init__(self,b,j,nu=.30,n=4096):
        self.b=b;self.j=j;self.A=AREAS[j]
        self.nu=nu;self.n=n
        spec=spec23(b,j) if b in ('C','S5','S15')else jread('25_contours.json')['sections'][b+'_'+REGIONS[j]]
        sec=decode(spec)
        self.I=props(flat(sec))[2]
        self.parts=[Flex(p,m['radius']/SCALE,nu,n)for p,m in zip(sec,spec['maps'])]
        self.J=sum(q.J for q in self.parts)
        self.a=np.array([q.area/self.A for q in self.parts])
        # Each row includes a transverse-force lever arm from a displaced centre.
        self.h=np.stack([q.moments+np.array([-q.c.imag,q.c.real])for q in self.parts])
    def share(self,rule):
        if self.j==5 or rule=='area':return self.a
        if rule=='large':return np.array([1.,0.])
        if rule=='equal':return np.array([.5,.5])
        if rule=='inertia':
            J=np.array([q.J for q in self.parts]);return J/J.sum()
        portion=float(rule)
        assert 0<=portion<=1
        return np.array([portion,1.-portion])
    def matrices(self,layers=9,rule='area',divide=True):
        a=self.share(rule)
        torque=a@self.h
        if isinstance(layers,int):s=np.linspace(0,1,layers)
        else:s=np.asarray(layers,float)
        rows=[];locations=[]
        for i,q in enumerate(self.parts):
            z,u,V=q.fields(s*q.logr)
            X=(z+q.c).ravel()
            twist=V[2].ravel()/self.J
            H=a[i]*V[:2].reshape(2,-1)-torque[:,None]*twist
            P=np.column_stack([*bend(X,self.I),1000.*twist.real,1000.*twist.imag,H[0].real,H[0].imag,H[1].real,H[1].imag])
            rows.append(P);locations.append(X)
        return np.concatenate(locations),np.vstack(rows)
    def audit(self):
        result=[]
        for i,q in enumerate(self.parts):
            r=q.balance()
            r2=q.balance(64)
            check={k:max(r[k],r2[k])for k in r if k!='order'}
            assert check['face']<1.e-7 and check['force']<1.e-6 and check['flex_mm']<1.e-5 and check['twist']<1.e-6
            result.append(dict(body=self.b,region=REGIONS[self.j],nu=self.nu,n=self.n,part=i,
                J=q.J,x=q.c.real,y=q.c.imag,Vx_mm=q.moments[0],Vy_mm=q.moments[1],**check))
        return result
def circle():
    # Concentric homogeneous circular annulus under transverse shear Vx.
    # For Vx=1, principal-axis a=1/I. Psi=p*x+c*r*cos(theta)+d/r*cos(theta)
    # after choosing p=-(x²+y²)/4. Impose zero radial traction on both rims.
    rows=[]
    for ratio in (.15,.5,.77):
        for nu in (0.,.30,.45):
            Ro=50.;Ri=ratio*Ro
            q=Flex([ellipse(Ro,Ro),ellipse(Ri,Ri,sgn=-1)],ratio,nu,256)
            z,u,V=q.fields(np.linspace(0,q.logr,32))
            a=1/q.I[1]
            # nu z^2/2 term, sign fixed by Vx. The two radial conditions
            # give c-d/R^2=(3/4+nu/2)R² on the inner and outer rims.
            c=(.75+nu/2)*(Ro*Ro+Ri*Ri);d=(.75+nu/2)*Ro*Ro*Ri*Ri
            dx=-(3*z.real**2+z.imag**2)/4+c
            dy=-.5*z.real*z.imag
            ans=a*(dx+1j*dy-d/np.conj(z)**2-nu*z*z*.5)/(2*(1+nu))
            e=abs(V[0]-ans).max()/abs(ans).max()
            assert e<1.e-9
            rows.append(dict(ratio=ratio,nu=nu,radial=32,angles=256,error=e))
    return rows
def validate():
    allrows=[];table=circle()
    print('closed circular annuli',max(r['error']for r in table))
    csvout('26_circles.csv',table)
    for b,j,nu in itertools.product(('S15','C','T25','R25'),REGIONS,(.15,.30,.45)):
        d=Six(b,j,nu,n=2048)
        vals=d.audit();allrows.extend(vals)
        print(b,j,nu,'force %.3g moment %.3g mm face %.3g'%tuple(max(r[k]for r in vals)for k in ('force','flex_mm','face')),flush=True)
    csvout('26_balance.csv',allrows)
if __name__=='__main__':validate()
