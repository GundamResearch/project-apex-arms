"""AF. Matched stage marginals. Hidden transient variation within prey class.
C evaluates one rational quadratic per stage, tested against explicit small mixtures.
"""
from exact_body import *
from axes import components_3,collect_shapes,GRID
from design import envelope
from io_apex import *
from dataclasses import dataclass,asdict
from functools import lru_cache
def split_mean(P,rho,shape):
    c,d={'symmetric':(np.sqrt(rho),np.sqrt(rho)),'high':(rho/.8,.8),'low':(.8,rho/.8)}[shape] if rho else (0.,0.)
    if min(c,d)<0. or max(c,d)>=1:raise ValueError((rho,shape))
    L=(1.-c)*P;H=P+d*(1.-P)
    w=c*P/(c*P+d*(1.-P)) if rho else np.zeros_like(P)
    x=w*H+(1.-w)*L
    v=w*(H-P)**2+(1.-w)*(L-P)**2
    np.testing.assert_allclose(x,P,atol=2.e-16,rtol=5.e-15)
    np.testing.assert_allclose(v,P*(1.-P)*rho,rtol=3.e-12,atol=1.e-16)
    for t in (L,H,w):
        assert np.min(np.diff(t[P.argsort()]))>=-1.e-14
    return L,H,w
@dataclass(frozen=True)
class Hidden:
    first:float=0.
    second:float=0.
    shape:str='symmetric'
    def values(self,a):
        for P,rho in [(np.exp(-a.t),self.first),(np.exp(a.t-a.s),self.second)]:
            yield P,*split_mean(P,rho,self.shape)
    def rows(self,a):
        return np.concatenate([np.stack([P,L,H,L*H]) for P,L,H,_ in self.values(a)])
    def full(self,a,y):
        U,V,s=a.mv(y)
        w=[]
        for u,(P,L,H,t) in zip((U,V),self.values(a)):
            # Explicit average over both realizations, separate from the C rule.
            def change(k):return k/(k+(1.-k)*np.exp(-u[:,None]))
            w.append((1.-t)*change(L)+t*change(H))
        q=a.evaluate(y,a.t)
        prob=w[0]*w[1]*s[:,None]
        q[:,a.n:2*a.n]*=prob/q[:,:a.n]
        q[:,:a.n]=prob
        return q
    def gradients(self,a,stock,n):
        C,W,U,V=components_3(a,stock,n)
        A=W@(-np.expm1(-a.t))
        B=W@(-np.expm1(a.t-a.s))
        return C+U*A[:,None]*(1.-self.first)+V*B[:,None]*(1.-self.second)
    def slope(self,a,f):
        stock,n=a.inputs(f)
        return self.gradients(a,stock[None,:],np.array([n]))[0,0]
@lru_cache(maxsize=2)
def hidden_lib(vector):
    def read(k):return (ROOT/'src'/k).read_text('utf8')
    base=read('individuals.c')
    direct_text=read('direct.h')
    t=direct_text.index('    const double *u0=')
    body=direct_text[:t]+read('hidden.h')
    lo=base.index('static inline void interpolate(');hi=base.index('API void evaluate_bodies(')
    text='\n'.join([read('draws.h'),base[:lo],body,base[hi:],read('quantitative.c')])
    path=WORK/('hidden_'+hashlib.sha256(text.encode()).hexdigest()[:12]+'.c')
    WORK.mkdir(exist_ok=True,parents=True)
    if not path.exists():path.write_bytes(text.encode())
    sim=C.CDLL(str(cc(vector,path)))
    old=addon(vector).quantitative
    sim.quantitative.argtypes=old.argtypes;sim.quantitative.restype=old.restype
    sim.evaluate_bodies.argtypes=[C.c_void_p]*5;sim.evaluate_bodies.restype=None
    return sim
def engine(a,h,vector=None):
    q=direct(a,a.t,vector);m=q.m
    m.table=arr(np.r_[m.table[:204],h.rows(a).ravel(),m.table[204+2*a.n:]])
    assert len(m.table)==204+8*a.n+a.m.G
    m.dll=q.dll=hidden_lib(m.vector)
    return q
def components(a):
    _,stock,_,n=collect_shapes(a.m)
    C,W,U,V=components_3(a,stock,n)
    A=U[0]*(W@(-np.expm1(-a.t)))
    B=V[0]*(W@(-np.expm1(a.t-a.s)))
    assert np.all(A<0.) and np.all(B>0.)
    return C[:,0],A,B
def audit_h(n=512):
    rng=np.random.default_rng(81402903)
    rows=[]
    for j,w in enumerate([BASELINE]+envelope(3,26064073)):
        for style in ['ends','log']:
            a=Factorization(basis(w,designs()[style]))
            for i,h in enumerate([Hidden(),Hidden(.25),Hidden(0.,.5),Hidden(.25,.25),Hidden(.1,.25,'low'),Hidden(.5,.1,'high')]):
                sim=engine(a,h,False)
                lo,hi=sim.m.bounds.T
                y=np.r_[np.zeros((1,3)),rng.uniform(lo,hi,size=(n,3)),lo[None],hi[None]]
                exact=h.full(a,y)
                dg=h.slope(a,.735)
                err0=max(abs(exact[0,:2*a.n]-a.reference[:2*a.n]))
                for v in ([True,False] if has_simd() else [False]):
                    mode=engine(a,h,v)
                    native=mode.m.evaluate(y)
                    rel=np.max(abs(native-exact)/np.maximum(1.e-14,abs(exact)))
                    steps=np.array([[-2.e-6,0.,0.],[2.e-6,0.,0.]])
                    stock,n0=a.inputs(.735)
                    food=mode.m.evaluate(steps)
                    _,_,pay,_=a._parts(stock,n0)
                    E=food[:,a.n:2*a.n]
                    den=1.+w.interference*n0+(E@stock)/food[:,2*a.n+1]
                    fit=w.survival+(1.-w.survival)*((E@pay)/(food[:,2*a.n]*den))**w.selection
                    err1=abs(dg-np.diff(np.log(fit))[0]/4.e-6)
                    assert rel<1.e-10 and err0<1.e-12 and err1<2.e-6,(rel,err0,err1)
                    rows.append(dict(world=j,style=style,law=i,vector=int(v),traits=len(y),max_rel=rel,reference_error=err0,directional_error=err1))
    return pd.DataFrame(rows)
if __name__=='__main__':
    t=audit_h(120)
    print(t[['max_rel','reference_error','directional_error']].max())
