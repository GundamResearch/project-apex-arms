"""Boundary evaluation by a direct, periodic Nyström method.

Sections in mm. Twist 1 / mm, shear modulus 1. For unit twist
t=grad(w) + (-y,x), div(t)=0, curl(t)=2, n.t=0.
w is harmonic and represented by a log single layer on *all* loops of
one component with zero total density. All components share the twist.
"""
from shape21 import *
from scipy.linalg import solve
from scipy.signal import resample

def sizes(pair,h,nmin=72):
    return [2*next_fast_len(max(nmin//2,1+int(q.k[-1]),math.ceil(.5*q.period/h))) for q in pair]
def deriv(A,order=1):
    n=len(A);k=np.fft.fftfreq(n,1./n)
    if n%2==0 and order%2:k[n//2]=0
    a=np.fft.ifft(np.fft.fft(A)*(1j*k)**order)
    return a.real if np.isrealobj(A) else a
def cutoff_ratio(a):
    s=abs(np.fft.fft(a))
    return s[abs(np.fft.fftfreq(len(a)))>=.42].sum()/max(1.,s.sum())
def solution(pair,h,independent=True):
    # Local origin avoids loss of significance between disconnected parts.
    area,c,I=props(pair);Ip=float(sum(I[:2]));nn=sizes(pair,h);N=sum(nn)
    zz=[q.grid(n)for q,n in zip(pair,nn)]
    z,d,dd=[np.concatenate(a)for a in zip(*zz)]
    z=z-c
    v=np.abs(d)
    tau=d/v
    normal=-1j*tau
    mass=v/np.repeat(nn,nn)
    blocks=[slice(a,a+n)for a,n in zip(np.cumsum([0]+nn[:-1]),nn)]
    # Interior normal derivative = -q/2 + PV D'_log q
    A=np.empty((N+1,N+1),order='F')
    indices=np.arange(N)
    diag=-.5*dot(normal,dd)/(v*v)
    for s in range(0,N,128):
        ii=indices[s:s+128]
        r=z[ii,None]-z
        r[np.arange(len(ii)),ii]=1.
        a=dot(normal[ii,None],r)/(r.real*r.real+r.imag*r.imag)
        a[np.arange(len(ii)),ii]=diag[ii]
        A[ii,:N]=a*mass
    A[indices,indices]-=.5
    A[-1,:N]=mass/mass.sum()
    A[:N,-1]=1
    A[-1,-1]=0
    g=-dot(normal,1j*z)
    data=solve(A,np.r_[g,0.],assume_a='gen',overwrite_a=True,check_finite=False)
    del A
    q=data[:-1];m=mass*q
    # Remove a pure periodic cotangent in the tangential derivative kernel.
    # The removed Hilbert transform and log term are integrated in Fourier space.
    tan=np.zeros(N);w=np.zeros(N)
    # The denominator includes v*v' * du^3. Its product with the pole
    # makes this REGULAR part +v'/(2 v^2), unlike the normal diagonal.
    vdiag=.5*dot(tau,dd)/(v*v)
    for bi,(sl,n)in enumerate(zip(blocks,nn)):
        phase=np.pi*np.arange(n)/n
        cot=np.zeros(n);cot[1:]=.5/np.tan(phase[1:])
        logp=np.zeros(n);logp[1:]=np.log(2*np.sin(phase[1:]))
        k=np.fft.fftfreq(n,1./n)
        ft=np.fft.fft(v[sl]*q[sl])
        ht=-.5j*np.sign(k);ht[n//2]=0
        tan[sl]=np.fft.ifft(ft*ht).real/v[sl]
        logw=np.zeros(n);logw[1:]=-.5/abs(k[1:])
        if independent:w[sl]=np.fft.ifft(ft*logw).real
        for s in range(0,n,128):
            l=np.arange(s,min(s+128,n))
            i=l+sl.start
            j=np.arange(len(i))
            r=z[i,None]-z
            r[j,i]=1.
            r2=r.real*r.real+r.imag*r.imag
            b=dot(tau[i,None],r)/r2
            diff=(l[:,None]-np.arange(n))%n
            b[:,sl]-=cot[diff]/v[i,None]
            b[j,i]=vdiag[i]
            tan[i]+=b@m
            if independent:
                a=.5*np.log(r2)
                a[:,sl]-=logp[diff]
                a[j,i]=np.log(v[i])
                w[i]+=a@m
    shear=tan+dot(1j*z,tau)
    # Green's theorem: integral of (r²/2)*t.dl = J + Ip
    J=np.pi*np.sum(abs(z)**2*shear*mass)-Ip
    assert 0<J<Ip*(1+1e-8),(J,Ip)
    diag=dict(N=N,Ip=Ip,J=J,jump=abs(data[-1]),charge=abs(np.sum(m))/mass.sum(),
              stokes=abs(np.pi*np.sum(mass*shear)/area-1),
              tail=max(cutoff_ratio(shear[u])for u in blocks),
              shear_max=abs(shear).max(),energy_rel=-1.,tangent_error=-1.)
    if independent:
        Jenergy=Ip-2*np.pi*np.sum(w*mass*g)
        wt=np.concatenate([deriv(w[sl])for sl in blocks])/v
        diag.update(energy_rel=abs(Jenergy/J-1),tangent_error=abs(tan-wt).max()/abs(shear).max())
    return [shear[sl].copy()for sl in blocks],diag
def solve_all(sec,h,independent=True):
    results=[solution(pair,h,independent)for pair in sec]
    gs,ds=zip(*results)
    A,c,I=props(flat(sec))
    J=sum(d['J']for d in ds)
    diag=dict(n=sum(d['N']for d in ds),J=J,**{k:max(d[k]for d in ds)for k in
        ['jump','charge','stokes','tail','energy_rel','tangent_error']})
    return dict(sec=sec,gs=flat(gs),A=A,c=c,I=I,J=J,diag=diag)
def bend(z,I):
    ixx,iyy,ixy=I
    f=1.e3/(ixx*iyy-ixy*ixy)
    return f*(iyy*z.imag-ixy*z.real),f*(ixy*z.imag-ixx*z.real)
def boundary(d,h=None,mult=1,ns=None):
    """x,y in mm, px,py MPa per N.m, t MPa shear per N.m. Use F/A separately."""
    loops=flat(d['sec']);z=[];g=[];speed=[];nlist=[]
    for i,(loop,s)in enumerate(zip(loops,d['gs'])):
        n=ns[i]if ns is not None else (sizes([loop],h)[0] if h else len(s)*mult)
        x,dx=loop.grid(n,1)
        z.append(x-d['c']);speed.append(abs(dx))
        g.append(resample(s,n)if len(s)!=n else s);nlist.append(n)
    z=np.concatenate(z);g=np.concatenate(g)
    f=np.column_stack([*bend(z,d['I']),1.e3*g/d['J']])
    return z,np.concatenate(speed),f,nlist
def analytic(a,b,rho,rot,center,h):
    pair=[ellipse(a,b,rot,center)]
    if rho>0:pair.append(ellipse(a*rho,b*rho,rot,center,-1))
    fields,diag=solution(pair,h)
    J=math.pi*a**3*b**3/(a*a+b*b)*(1-rho**4)
    err=[]
    for u,s in zip(pair,fields):
        z,d=u.grid(len(s),1)
        z=(z-center)*np.exp(-1j*rot)
        exact=2*(-a*a*z.imag+1j*b*b*z.real)/(a*a+b*b)*np.exp(1j*rot)
        err.append(abs(exact-s*d/abs(d)).max()/abs(exact).max())
    return dict(a=a,b=b,rho=rho,rot=rot,offset_x=center.real,offset_y=center.imag,exact_J=J,
                J_rel=abs(diag['J']/J-1),shear_rel=max(err),**diag)
def selftest():
    configs=[(10.,10.,0.),(10.,10.,.72),(100.,49.,0.),(80.,37.,.58),(20.,65.,.78),(130.,24.,.5)]
    rows=[analytic(a,b,rho,phi,pt,.6)for a,b,rho in configs for phi,pt in [(0.,0j),(1.704,241.-372j)]]
    for r in rows:
        print('analytic',r['a'],r['b'],r['rho'],r['N'],'J %.2g shear %.2g energy %.2g'%(r['J_rel'],r['shear_rel'],r['energy_rel']))
    assert max(max(r['J_rel'],r['shear_rel'],r['energy_rel'])for r in rows)<2e-9
    return rows
if __name__=='__main__':
    rows=selftest()
    csvout('21_ellipses.csv',rows)
    if '--basic'not in sys.argv:
        for b,j in itertools.product('SBL',REGIONS):
            sec=sections(b,j,5.)
            for h in (1.2,.6,.3):
                t=time.perf_counter();sol=solve_all(sec,h)
                z,v,f,nn=boundary(sol,mult=6)
                print(b,j,h,'%4d %.5f %.5f'%(sum(nn)//6,sol['J']*1e-6,abs(f[:,2]).max()*1e3),
                      ' '.join('%s %.2g'%(k,x)for k,x in sol['diag'].items() if k not in ('n','J')),
                      '%.3f s'%(time.perf_counter()-t),flush=True)
