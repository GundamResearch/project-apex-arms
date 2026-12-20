"""Independent finite Laurent-map sections with closed torsion fields.

Material annulus r <= |w| <= 1 mapped by a Laurent polynomial. All input
coefficients are stored as integers. Positive modes are specified on the
outside and negative modes on the inside to avoid exponentially large values.
This file is a floating-point constructor and diagnostic. The fixed-precision
outward-enclosure checker is separate. No assumption of exact shape matching.
"""
from search22 import *
from scipy.interpolate import CubicSpline
from scipy.linalg import solve
from scipy.signal import resample
SCALE=10**12
ANN=OUT/'annulus23'
def ic(z):return [round(z.real*SCALE),round(z.imag*SCALE)]
def dc(v):return complex(*v)/SCALE
def ccw(pair):return [pair[0],Curve(pair[1].c[::-1],pair[1].period)]
def hmeasure(pair,n=512):
    """Condenser potential U with outside 0 and inside -1.
    A zero-total logarithmic single layer plus a free constant represents U.
    Both contours are parameterized CCW. The density times speed equals
    minus the interior normal derivative times speed on each component.
    """
    loops=ccw(pair)
    z,d=map(np.concatenate,zip(*(u.grid(n,1)for u in loops)))
    N=2*n
    k=np.fft.fftfreq(n,1/n)
    s=np.zeros(n);s[1:]=-.5/abs(k[1:])
    T=np.fft.ifft(s).real
    q=np.zeros(n);q[1:]=np.log(2*np.sin(np.pi*np.arange(1,n)/n))
    G=(T-q/n)[(np.arange(n)[:,None]-np.arange(n))%n]
    Z=np.empty((N+1,N+1),order='F')
    for j in range(0,N,128):
        i=np.arange(j,min(j+128,N))
        r=abs(z[i,None]-z)
        r[np.arange(len(i)),i]=abs(d[i])
        Z[i,:N]=np.log(r)/n
    Z[:n,:n]+=G;Z[n:N,n:N]+=G
    Z[:N,-1]=1.
    Z[-1,:N]=1./n
    Z[-1,-1]=0.
    h=solve(Z,np.r_[np.zeros(n),-np.ones(n),0.],assume_a='gen',check_finite=False,overwrite_a=True)
    L=-1./h[:n].mean()
    assert L>0 and abs(h[:N].mean())<1.e-9
    weights=[-L*h[:n],L*h[n:N]]
    assert min(v.min()for v in weights)>0.
    return np.exp(-L),weights
def inverse_theta(f):
    k=np.fft.fftfreq(len(f),1./len(f));a=np.fft.fft(f)
    a[0]=0.;a[1:]/=(1j*k[1:])
    if len(f)%2==0:a[len(f)//2]=0
    e=np.fft.ifft(a).real;e-=e[0]
    t=2*np.pi*np.arange(len(f)+1)/len(f)
    theta=t+np.r_[e,0.]
    p=CubicSpline(theta,t-theta,bc_type='periodic')
    return lambda u:u+p(u)
def harmonics(pair,n=512,sample=4096):
    r,weights=hmeasure(pair,n=n)
    u=2*np.pi*np.arange(sample)/sample
    loops=ccw(pair)
    ab=[inverse_theta(np.fft.ifft(np.fft.fft(resample(v,sample))).real)for v in weights]
    def coords(curve,ang):
        values=np.zeros(len(ang),complex);q=np.exp(1j*ang)
        for a in curve.c[::-1]:values=values*q+a
        return values*np.exp(-1j*(len(curve.c)//2)*ang)
    z=[coords(f,a(u))for f,a in zip(loops,ab)]
    rot=np.angle(np.fft.fft(z[0])[1]/np.fft.fft(z[1])[1])
    z[1]=coords(loops[1],ab[1](u+rot))
    return r,z,min(w.min()for w in weights)
def encode(r,z,K):
    a,b=[np.fft.fft(t)/len(t)for t in z]
    return dict(radius=int(round(SCALE*r)),outer=[ic(x)for x in a[1:K+1]],inner=[ic(x)for x in b[-1:-K-1:-1]])
def raw_pair(x):
    r=x['radius']/SCALE
    a=np.array([dc(c)for c in x['outer']])
    b=np.array([dc(c)for c in x['inner']]);h=r**np.arange(1,len(a)+1)
    co=np.r_[(b*h)[::-1],0j,a]
    ci=np.r_[b[::-1],0j,a*h]
    loops=[]
    for c in (co,ci[::-1]):
        q=Curve(c,1.)
        q.period=2*np.pi*abs(q.grid(4096,1)[1]).max()
        loops.append(q)
    return loops
def decode(item):
    areas=item['areas']
    if len(areas)==1:centers=[0j]
    else:
        a=dc(item['center'])
        centers=[a,-a*areas[0]/areas[1]]
    sec=[]
    for x,A,ct in zip(item['maps'],areas,centers):
        pair=raw_pair(x)
        a,c,I=props(pair)
        f=np.sqrt(A/a)
        sec.append([s.moved(ct-f*c,f)for s in pair])
    return sec
def closed(pair,r,n=4096):
    """phi=|z|²/2 + H. On each rim, H cancels all nonconstant modes
    of |z|²/2. No log mode -> single-valued warping. The radial derivative
    in log(radius) is a finite series. Divide by metric speed for shear.
    """
    k=np.abs(np.fft.fftfreq(n,1./n))
    x=r**k;d=1-x*x;d[0]=1.
    a=k*(1+x*x)/d;b=2*k*x/d
    A,c,I=props(pair)
    z,dz=map(np.stack,zip(*(t.grid(n,1)for t in ccw(pair))))
    z-=c
    rr=abs(z)**2
    h=-.5*np.fft.fft(rr,axis=1)
    H=np.array([a*h[0]-b*h[1],b*h[0]-a*h[1]])
    G=dot(z,-1j*dz)+np.fft.ifft(H,axis=1).real
    speed=abs(dz)
    V=G/speed
    J=np.pi*np.mean(rr[0]*G[0]-rr[1]*G[1])-I[0]-I[1]
    assert abs(np.pi*(G[0].mean()-G[1].mean())/A-1)<1e-9
    return [V[0],-np.roll(V[1,::-1],1)],J
def tofield(spec,n=4096):
    sec=decode(spec)
    A,c,I=props(flat(sec));gs=[];J=0.
    for pair,m in zip(sec,spec['maps']):
        s,v=closed(pair,m['radius']/SCALE,n)
        gs.extend(s);J+=v
    return dict(sec=sec,gs=gs,A=A,c=c,I=I,J=J)
def mapping(sec,j,K=64,n=768,sample=8192):
    meas=[harmonics(pair,n,sample)for pair in sec]
    maps=[encode(r,z,K)for r,z,_ in meas]
    center=props(sec[0])[1]
    spec=dict(areas=[22050]if j==5 else[15900,6725],maps=maps,center=ic(center)if j==3 else[0,0])
    new=decode(spec)
    delta=[];star=[]
    for p,(_,t,_)in zip(new,meas):
        v=[q.grid(sample,1)for q in ccw(p)]
        delta.append(max(abs(a-z).max()for (a,_),z in zip(v,t)))
        # Monotone polar argument measured from f_0, for a later rigorous check.
        ctr=p[0].c[K]
        star.append(min(np.min(cross(a-ctr,d)/abs(a-ctr)**2)for a,d in v))
    return spec,dict(displacement=max(delta),displacements=delta,star=min(star),
                theta_min=min(u[2]for u in meas),moduli=[u[0]for u in meas])
def validation(spec,h=.8):
    direct=tofield(spec)
    bem=solve_all(direct['sec'],h)
    v=compare_fields(direct,bem)
    return {**v,**bem['diag']}
def pilot_map():
    for j in REGIONS:
        for b in ('S','C'):
            if b=='S':sec=sections(b,j,15.)
            else:
                F=Fouriers(j);sec=F.curves(np.array(jread(f'22_try_cold{j}.json')['x']))
            for K in (24,48,96):
                spec,rec=mapping(sec,j,K,n=512)
                print(j,b,K,'max diff %.6g mm min theta %.3f star %.3f'%(
                    rec['displacement'],rec['theta_min'],rec['star']),np.round(rec['moduli'],5))
            print('vs BEM',validation(spec))
if __name__=='__main__':pilot_map()
