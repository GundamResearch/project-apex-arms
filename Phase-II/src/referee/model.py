"""A small portable implementation of the published arm problem.
Requires only NumPy and python-flint. Units are SI unless a name specifies otherwise.
No simulator, raycaster, GPU or source search tree is imported.
"""
from decimal import Decimal
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import os,json,hashlib,sys
import numpy as np
from flint import arb as R,ctx
if not __debug__:raise RuntimeError('Run with Python assertions enabled.')
ctx.prec=int(os.getenv('APEX_PROOF_PREC','144'))
if ctx.prec<100:raise ValueError('precision')
HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
if not DATA.is_dir():DATA=Path(os.environ['APEX_LIB'])/'Source/Review'
def H(x):
    if isinstance(x,R):return x
    if isinstance(x,Fraction):return R(x.numerator)/x.denominator
    return R(str(x))
def vector(x):return tuple(H(t) for t in x)
def times(a,b):return tuple(a*v for v in b)
def plus(a,b):return tuple(u+w for u,w in zip(a,b))
def minus(a,b):return tuple(u-w for u,w in zip(a,b))
def cross(x,y):
    i,j,k=x;p,q,r=y
    return j*r-k*q,k*p-i*r,i*q-j*p
def inner(a,b):return sum(u*v for u,v in zip(a,b))
def squares(a):return sum(x*x for x in a)
def unit(x):return times(1/squares(x).sqrt(),x)
def midpoint(a):return np.array([float(v.mid()) for v in a])
def continuous(a,b):return H(a).union(H(b))
def deg(x):return H(x)*R.pi()/180
def exact(z):return int(z.unique_fmpz())
def floor(x):return exact(x.lower().floor())
def ceil(x):return exact(x.upper().ceil())
def box(x,y):return tuple(continuous(u,v) for u,v in zip(x,y))
I,J,K=[vector(x) for x in np.eye(3,dtype=int)]
BASIS=(I,J,K)
# Quaternion formula, algebraically independent implementation from the
# application's Rodrigues and interval half-angle contact solver.
def around(a,t):
    s=(t/2).sin();v=times(s,a);w=(t/2).cos()
    def op(p):
        b=cross(v,p)
        return plus(p,times(2,plus(times(w,b),cross(v,b))))
    return op
def diskbase(u):
    f=unit(cross(u,K))
    b=cross(f,u)
    return u,b,f
def specified(base,tilt,az):
    u,b,f=base
    a=deg(tilt);v=deg(az)
    return plus(times(a.cos(),u),times(a.sin(),plus(times(v.cos(),b),times(v.sin(),f))))
def disk(base,x,y):
    u,b,f=base
    return plus(plus(times(x,b),times(y,f)),times((1-x*x-y*y).sqrt(),u))
def ball(x,r):return H(x)+R(0,1)*H(r)
@lru_cache
def raw():
    d=json.loads((DATA/'declared.json').read_text(),parse_float=Decimal)
    with (DATA/'rig.npz').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==d['sha256']
    with np.load(DATA/'rig.npz',allow_pickle=False) as z:
        h={k:z[k] for k in z.files}
    return d,h
def weights(m,excess):
    # Algebraic Coulomb inequality in the contact frame. n=(0,c,-s).
    a=deg(2)
    z=H(m)*H('9.80665')/2
    theta=deg(45)+a
    y=z*theta.tan()*H(excess)
    return R(0),y,z
def radius(m):
    return (H(m)*3/(4*R.pi()*950*H('.49'))).root(3)
def target(m):
    return -radius(m)/(1+(H('.7')*deg(2).tan())**2).sqrt()
def pressure_vector():return R(0),deg(2).cos(),-deg(2).sin()
def support_candidates(p,w):
    """All raw indices with a possible maximum projection.
    The pivot query is approximate. Rejections require an exact integer
    upper bound strictly below the projection of that particular vertex."""
    assert p.dtype=='i8' and abs(p).max()<1000000
    if len(p)==1:return np.zeros(1,'i8')
    ref=p[(p@midpoint(w)).argmax()]
    delta=p-ref
    L=10**10
    a=np.array([floor(x*L) for x in w],'i8')
    b=np.array([ceil(x*L) for x in w],'i8')
    assert max(abs(a).max(),abs(b).max())<10**11
    z=(np.maximum(0,delta)@b+np.minimum(0,delta)@a)
    assert (z>=0).any()
    return np.nonzero(z>=0)[0]
class Rig:
    def __init__(self):
        d,h=raw();self.record=d
        self.origin=vector(d['hip_origin'])
        self.axes=[unit(vector(d['axes'][name])) for name in ('Shoulder','Elbow','Wrist')]
        self.base=diskbase(times(-1,self.axes[0]))
        self.spacer=times(H(d['length_mm'])/1000,unit(vector(d['spacer'])))
        self.O=vector(d['pins']['Shoulder'])
        self.J=[self.O,vector(d['pins']['Elbow']),plus(vector(d['pins']['Wrist']),self.spacer)]
        self.shift=times(R(1)/10**9,vector(d['move_nm']))
        self.rawpin=plus(self.O,self.origin)
        self.uncertainty=d['tolerance']
        self.mass=[ball(v,d['tolerance']) for v in d['kg']]
        self.C=[tuple(ball(k,d['tolerance']) for k in pos) for pos in d['com']]
        self.palm=h['hand']
        self.pin_um=np.array([1440670,-400676,2499780],dtype='i8')
        self.vertices=self.palm-self.pin_um
        self.correction=plus(self.spacer,minus(times(R(1)/10**6,vector(self.pin_um)),self.rawpin))
        assert len(self.vertices)==14881 and self.vertices.dtype=='i8' and abs(self.vertices).max()<1000000
        self.n=pressure_vector()
        self.make_sites(h)
    def make_sites(self,h):
        # Verify the shortlisted points by reconstructing them from *different*
        # coordinate frames, without rounding the pivot to micrometres.
        e=h['pairs']
        if e.dtype!='i8' or e.shape[1]!=8:raise ValueError()
        def compute(t,j):
            v=h[t];f=h[t+'_f']
            assert abs(v).max()<10000000 and f.min()>=0 and f.max()<len(v)
            assert e[:,j].min()>=0 and e[:,j].max()<len(f)
            w=e[:,2+j*3:5+j*3]
            assert np.min(w)>=0 and (w.sum(1)==10**8).all()
            return (v[f[e[:,j]]]*w[:,:,None]).sum(1)
        self.upper=compute('upper',0)
        self.fixed=compute('girdle',1)
        x=self.upper*1.e-14-midpoint(self.rawpin)
        y=(self.fixed*1.e-14-midpoint(self.origin))*[1,-1,1]-midpoint(plus(self.O,self.shift))
        self.hint=x,y
    @lru_cache(maxsize=4096)
    def material(self,k):
        u=minus(times(R(1)/10**14,vector(self.upper[k])),self.rawpin)
        v=minus(times(R(1)/10**14,vector(self.fixed[k])),self.origin)
        y=minus((v[0],-v[1],v[2]),plus(self.O,self.shift))
        return u,y
    @lru_cache(maxsize=16384)
    def lever(self,k):
        return plus(times(R(1)/10**6,vector(self.vertices[k])),self.correction)
    def selfgravity(self,j):
        return tuple(sum(self.mass[l]*(self.C[l][i]-self.J[j][i])*H('9.80665') for l in range(j,3)) for i in range(3))
    def subset(self,n=16):
        # Cartesian square covers the projection of the entire cone.
        # Over-covering corners cannot discard any valid solution.
        assert deg(20).sin()<H('.35')
        edges=[H('.7')*i/n-H('.35') for i in range(n+1)]
        turns=[continuous(deg(60)*i/n,deg(60)*(i+1)/n) for i in range(n)]
        keep=np.zeros(len(self.vertices),dtype=bool)
        for j in range(n):
            for k in range(n):
                a=disk(self.base,edges[j].union(edges[j+1]),edges[k].union(edges[k+1]))
                for t in turns:
                    n0=around(a,-t)(self.n)
                    active=support_candidates(self.vertices,n0)
                    keep[active]=True
        return np.flatnonzero(keep)
