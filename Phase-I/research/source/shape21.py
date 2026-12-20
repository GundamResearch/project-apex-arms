"""Contour experiment. All coordinates in mm, angles in rad, exterior CCW.
The loops are measured *from masks*, never from a new fossil measurement.
No project imports. Requires NumPy and SciPy.
"""
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
import sys, os, csv, json, math, hashlib, itertools, time
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.fft import next_fast_len
HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent
OUT=HERE/'data'
PUB=ROOT/'publication'/'data' if (ROOT/'publication'/'data').exists() else OUT
NAMES={0:'LeftShank',2:'LeftThigh',3:'RightShank',5:'RightThigh'}
REGIONS={5:'thigh',3:'shank'}
ID={'thigh':5,'shank':3}
AREAS={5:22050.,3:22625.}
LAWS=('box','disk')
SIGMAS=(5.,1.25,2.5,3.75,7.5,10.,15.)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def csvout(path,rows):
    rows=list(rows)
    path=Path(path)
    if not path.is_absolute():path=OUT/path
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.with_suffix('.part').open('w',encoding='utf-8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    path.with_suffix('.part').replace(path)
def csvin(path):
    path=Path(path)
    if not path.is_absolute():path=OUT/path
    with path.open('r',encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def djson(path,obj):
    path=Path(path)
    if not path.is_absolute():path=OUT/path
    path.parent.mkdir(exist_ok=True,parents=True)
    def cvt(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x))
    path.with_suffix('.part').write_text(json.dumps(obj,indent=2,default=cvt,allow_nan=False,ensure_ascii=False)+'\n','utf-8')
    path.with_suffix('.part').replace(path)
def jread(path):
    path=Path(path)
    if not path.is_absolute():path=OUT/path
    return json.loads(path.read_text(encoding='utf-8-sig'))
def mask(b,j):
    name='L16_shapes.json' if b=='L' else 'B17_shapes.json'
    m=jread(PUB/name)[NAMES[j]][b]
    return np.array([list(s) for s in reversed(m['rows'])])=='1',float(m['pitch'])*1000.
def xy(z):return np.column_stack([z.real,z.imag])
def dot(a,b):return (a.conjugate()*b).real
def cross(a,b):return (a.conjugate()*b).imag
def polygon(z):
    y=np.roll(z,-1)
    c=cross(z,y)
    return c.sum()/2, ((z+y)*c).sum()/(3*c.sum())
def trace(m):
    # Directed edges, excluding all shared interior faces.
    out={}
    y,x=np.nonzero(m)
    assert y.min()>0 and x.min()>0 and y.max()<len(m)-1 and x.max()<m.shape[1]-1
    for dx,dy,z,d in [(0,-1,0,1),(1,0,1,1j),(0,1,1+1j,-1),(-1,0,1j,-1j)]:
        v=(x+1j*y+z)[~m[y+dy,x+dx]]
        for start in v:
            assert start not in out,'ambiguous corner'
            out[start]=start+d
    loops=[]
    while out:
        t=next(iter(out))
        vs=[]
        while not vs or t!=vs[0]:
            vs.append(t);t=out.pop(t)
        loops.append(np.asarray(vs))
    return loops
@lru_cache(None)
def outlines(b,j):
    m,p=mask(b,j)
    assert np.array_equal(mask(b,j-3)[0],m[::-1])
    cc,n=ndi.label(m)
    y,x=np.nonzero(m)
    c=x.mean()+.5+1j*(y.mean()+.5)
    groups=[]
    for h in range(1,n+1):
        z=[(v-c)*p for v in trace(cc==h)]
        z.sort(key=lambda u:-polygon(u)[0])
        assert len(z)==2 and polygon(z[0])[0]>0 and polygon(z[1])[0]<0
        assert abs(sum(polygon(u)[0] for u in z)-p*p*(cc==h).sum())<1e-7
        groups.append(z)
    groups.sort(key=lambda q:-polygon(q[0])[0])
    assert n==(2 if j==3 else 1)
    return groups

@dataclass
class Curve:
    # c_k complex Fourier coefficients in order -K,...,0,...,K.
    c:np.ndarray
    period:float # original perimeter, or conservative sampling scale
    @property
    def k(self):return np.arange(-(len(self.c)//2),len(self.c)//2+1)
    def grid(self,n,order=2):
        k=self.k
        assert n>2*k[-1],(n,k[-1])
        spec=np.zeros(n,complex)
        spec[k]=self.c*n
        fields=[np.fft.ifft(spec)]
        for d in range(1,order+1):
            spec[k]*=1j*k
            fields.append(np.fft.ifft(spec))
        return tuple(fields)
    def value(self,u,d=0):
        return np.exp(1j*np.outer(u,self.k))@(self.c*(1j*self.k)**d)
    def moved(self,center=0j,factor=1.):
        s=self.c*factor
        s[len(s)//2]+=center
        return Curve(s,self.period*abs(factor))
    def conjugate(self):
        return Curve(self.c.conj(),self.period) # reflect y and reverse traversal
    def geometry(self):
        n=next_fast_len(max(128,4*int(self.k[-1])+1))
        return integrate(*self.grid(n,1))
def integrate(z,dz):
    x,y=z.real,z.imag
    dx,dy=dz.real,dz.imag
    ix=lambda f:2*np.pi*np.mean(f)
    A=ix(x*dy-y*dx)/2
    return np.array([A,ix(x*x*dy)/2,-ix(y*y*dx)/2,
                     -ix(y**3*dx)/3,ix(x**3*dy)/3,ix(x*x*y*dy)/2])
def props(loops):
    A,X,Y,Ixx,Iyy,Ixy=np.sum([u.geometry()for u in loops],axis=0)
    c=complex(X,Y)/A
    return A,c,np.array([Ixx-Y*Y/A,Iyy-X*X/A,Ixy-X*Y/A])
def gauss(z,sigma):
    """Periodic linear B-spline followed by a physical Gaussian heat kernel.
    The n original equal steps imply exact linear coefficients FFT*sinc^2.
    Remove a common exponential factor, later absorbed by area restoration.
    """
    n=len(z);a=abs(np.roll(z,-1)-z);assert np.ptp(a)<1.e-8
    P=a.sum()
    h=2*np.pi*sigma/P
    K=math.ceil(math.sqrt(1+(9./h)**2))
    k=np.arange(-K,K+1)
    s=np.fft.fft(z-z.mean())[k%n]/n*np.sinc(k/n)**2
    s[K]=0j
    u=Curve(s*np.exp(-.5*h*h*np.maximum(k*k-1,0)),P)
    A,C=polygon(z)
    _,c,_=props([u])
    f=math.sqrt(A/u.geometry()[0])
    r=u.moved(C-f*c,f)
    r.period=P
    B,d,_=props([r])
    assert abs(B-A)<2e-7 and abs(d-C)<5.e-9
    return r
def sections(b,j,sigma):
    return [[gauss(z,sigma)for z in pair] for pair in outlines(b,j)]
def flat(sec):return [v for pair in sec for v in pair]
def ellipse(a,b,theta=0.,center=0j,sgn=1):
    return Curve(np.array([(a-sgn*b)/2,0.,(a+sgn*b)/2],complex)*np.exp(1j*theta)+[0j,center,0j],2*np.pi*max(a,b))
def poly_simple(z):
    """Reject self-intersection, including tangency, of the sampled polygon."""
    a=np.roll(z,-1)-z
    ij=cKDTree(xy(z+.5*a)).query_pairs(abs(a).max()*(1.+1e-10),output_type='ndarray')
    i,j=ij[(np.diff(ij,axis=1).ravel()>1)&(np.diff(ij,axis=1).ravel()<len(z)-1)].T
    if not len(i):return True
    d=z[j]-z[i]
    return not np.any(((cross(a[i],d)*cross(a[i],d+a[j]))<=0)&
                      ((cross(a[j],-d)*cross(a[j],-d+a[i]))<=0))
def winding(z,x):
    return int(np.rint(np.angle((np.roll(z,-1)-x)/(z-x)).sum()/(2*np.pi)))
def audit(sec):
    A,c,I=props(flat(sec))
    speed=[];curv=[];arcs=[];wall=[];ext=[];dr=[];points=0
    dist=lambda z,y:cKDTree(xy(z)).query(xy(y))[0].min()
    for pair in sec:
        pts=[]
        for loop in pair:
            n=next_fast_len(max(256,int(loop.period/.10),8*int(loop.k[-1])+1))
            z,d,dd=loop.grid(n)
            speed.append(abs(d).min()*2*np.pi/loop.period)
            curv.append((abs(cross(d,dd))/abs(d)**3).max())
            arcs.append(2*np.pi*abs(d).mean())
            dr.append(abs(np.roll(z,-1)-z).max())
            assert poly_simple(z)
            pts.append(z);points+=n
        ext.append(pts[0])
        if len(pts)>1:
            assert len(pts)==2 and winding(pts[0],pts[1][0])==1 and winding(pts[1],pts[0][0])==0
            wall.append(dist(*pts))
    gap=-1.
    if len(ext)>1:
        assert len(ext)==2 and winding(ext[0],ext[1][0])==0 and winding(ext[1],ext[0][0])==0
        gap=dist(*ext)
    # Differences exceed the sum of the two maximum chord lengths.
    if wall:assert min(wall)>2*max(dr)
    if gap!=-1.:assert gap>2*max(dr)
    return dict(area=A,cx=c.real,cy=c.imag,Ixx=I[0],Iyy=I[1],Ixy=I[2],components=len(sec),
                min_wall_mm=min(wall,default=-1.),gap_mm=gap,min_speed=min(speed),
                radius_min_mm=1/max(curv),length=sum(arcs),chord=max(dr),check_points=points)
def area_metrics(b,j,w):
    sec=sections(b,j,w)
    data=audit(sec)
    assert abs(data['area']-AREAS[j])<1e-6 and abs(complex(data['cx'],data['cy']))<1e-8
    return dict(body=b,region=REGIONS[j],sigma=w,**data)
if __name__=='__main__':
    rows=[]
    for w,b,j in itertools.product(SIGMAS,'SBL',REGIONS):
        t=area_metrics(b,j,w);rows.append(t)
        print(b,j,w,' '.join('%8.4f'%t[k] for k in ['min_wall_mm','gap_mm','min_speed','radius_min_mm','chord']))
    csvout('21_geometry.csv',rows)
