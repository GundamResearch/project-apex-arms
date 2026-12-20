"""A one-parameter bound on small-leg composite action using static equilibrium.
Internal assumption only: eta is an axial-strain transfer coefficient, not a ligament property.
"""
from common import *
import margin_capture as cap
from monitor import Meter
from scipy.signal import butter,sosfilt
from scipy.ndimage import label
from scipy.spatial import ConvexHull
OUT=cap.DIR/'coupling'
def basis(board):
    mask,d,c=board
    y,x=np.where(mask)
    q=np.c_[y+.5-c[1],-x-.5+c[0]]*d[::-1]
    idx,domains=label(mask)
    assert domains==2
    group=idx[y,x]
    center=np.zeros_like(q);h=[]
    for i in (1,2):
        which=np.flatnonzero(group==i)
        center[which]=q[which].mean(0)
        h.extend(which[ConvexHull(q[which]).vertices])
    h=np.array(h)
    da=d.prod()
    W=(q-center).T@(q-center)*da;D=center.T@center*da
    ev=np.linalg.eigvalsh(D)
    assert abs(ev[0])<=1.e-11*ev[1]
    beta=np.trace(np.linalg.solve(W,D))
    assert beta>0
    G=np.c_[np.ones(len(q)),q]
    def direct(eta):
        P=G.copy()
        P[:,1:]-=(1-eta)*center
        A=G.T@P*da
        B=np.linalg.solve(A.T,P.T)
        balance=abs(G.T@B.T*da-np.eye(3)).max()
        return B[:,h]*1.e-6,balance
    f0,r0=direct(0.)
    f1,r1=direct(1.)
    error=0.;balance=max(r0,r1)
    for eta in [.001,.05,.2,.49,.5,.8,.97,.999]:
        m,r=direct(eta)
        u=eta*(1.+beta)/(1.+eta*beta)
        error=max(error,abs(m-f0*(1-u)-f1*u).max()/abs(m).max())
        balance=max(balance,r)
    assert error<1.e-9 and balance<1.e-9
    return f0,f1,beta,error,balance,group[h]
def reduce_hull(L):
    # All material inequalities are linear for a fixed eta. Both signed extremes
    # survive a convex hull of the sampled time history. The interval below is also
    # reconstructed using all integration ticks for an independent check.
    return L[ConvexHull(L/np.max(abs(L),axis=0)).vertices]
def bounds(A,B,cap_MPa=100.):
    shift=B-A
    static=abs(shift)<1.e-11
    if np.any(abs(A[static])>cap_MPa+1.e-9):return 2.,-1.
    sign=np.sign(shift)
    nz=~static
    delta=shift[nz];aa=A[nz];sg=sign[nz]
    if not len(aa):return 0.,1.
    lo=max(0.,((-sg*cap_MPa-aa)/delta).max())
    hi=min(1.,((sg*cap_MPa-aa)/delta).min())
    if hi<lo:return 2.,-1.
    return lo,hi
def interpolate(eta,beta):
    return eta*(1.+beta)/(1.+eta*beta)
def inverse(u,beta):
    return u/(1.+beta-u*beta)
def single(L,G0,G1,beta):
    z0=L@G0;z1=L@G1
    lo,hi=bounds(z0,z1)
    e0,e1=abs(z0).max(),abs(z1).max()
    D=reduce_hull(L)
    u=D@G0;v=D@G1
    a,b=bounds(u,v)
    assert abs(a-lo)<1.e-9 and abs(b-hi)<1.e-9
    def peak(eta):
        w=interpolate(eta,beta)
        return abs(u*(1.-w)+v*w).max()
    smallest=largest=None
    if hi>=lo:
        smallest=inverse(lo,beta);largest=inverse(hi,beta)
        for val in [smallest,largest,.5*(smallest+largest)]:
            assert peak(val)<=100.+1.e-8
        if smallest>1.e-5:assert peak(smallest-1.e-5)>100.-1.e-9
        if largest<1.-1.e-5:assert peak(largest+1.e-5)>100.-1.e-9
    return dict(peak0=e0,peak1=e1,peak50=peak(.5),lower=smallest,upper=largest,vertices=len(D),beta=beta),np.array([peak(x) for x in np.linspace(0.,1.,101)])
def run():
    OUT.mkdir(exist_ok=True)
    start=time.perf_counter()
    sections=[];curves=[];totals=[];raw=[];arr=readtab(cap.DIR/'sections.csv')
    with Meter('coupling',.25) as mon:
        for k,c in cap.TARGETS:
            mon.stage=k+'_'+c
            key=[]
            for g in cap.CONTACT:
                for n,board,forces in cap.streams(k,c,g):
                    if 'Shank' not in n:continue
                    f0,f1,beta,err,resid,owner=basis(board)
                    q=sosfilt(butter(2,5.,fs=1.e4,output='sos'),forces[:,:,:3],axis=0)
                    for im,axis in enumerate(cap.MODES):
                        result,line=single(q[:,im],f0,f1,beta)
                        check=next(s for s in readj(cap.DIR/(f'{k}_{c}_{g}.json'))['checks'] if s['segment']==n and s['mode']==axis)
                        assert abs(result['peak1']-check['computed'])<1.e-7
                        if axis=='local':
                            r=next(s for s in arr if (s['key'],s['control'],s['ground'],s['shaft'])==(k,c,g,n))
                            assert abs(result['peak0']-float(r['isolated_MPa']))<1.e-7
                        z=dict(key=k,control=c,ground=g,shaft=n,mode=axis,interpolation=err,equilibrium=resid,n=len(q),points=len(owner),**result)
                        sections.append(z);key.append((z,line))
            assert len(key)==8
            for axis in ('local','published','both'):
                use=[item for item in key if item[0]['mode']==axis or axis=='both']
                peak=np.max([v for _,v in use],0)
                all_allowed=all(v['lower'] is not None for v,w in use)
                left=right=None
                if all_allowed:
                    l=max(v['lower'] for v,w in use);h=min(v['upper'] for v,w in use)
                    if l<=h:left=l;right=h
                d=dict(key=k,control=c,mode=axis,peak0=peak[0],peak25=peak[25],peak50=peak[50],peak75=peak[75],peak1=peak[-1],
                   eta_min=left,eta_max=right,usable=left is not None,n_histories=len(use))
                totals.append(d)
                for i,x in enumerate(peak):curves.append(dict(key=k,control=c,mode=axis,eta=i/100.,MPa=x))
                if axis=='both':print(k,c,left,right,peak[0],peak[-1],flush=True)
            table(OUT/'intervals.csv',sections);table(OUT/'summary.csv',totals);table(OUT/'sweep.csv',curves)
    rs=dict(n_histories=len(sections),n_steps=sum(d['n'] for d in sections),n_bounds=sum(d['n']*d['points']*2 for d in sections),
       max_interp=max(v['interpolation'] for v in sections),max_equilibrium=max(v['equilibrium'] for v in sections),seconds=time.perf_counter()-start)
    writej(OUT/'verification.json',rs);checkpoint('shank_coupling',**rs);print(rs)
if __name__=='__main__':run()