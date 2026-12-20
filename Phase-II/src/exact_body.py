"""Alternative C/FP64 individual model eliminating trait interpolation entirely.
Each region's axial, transverse and translation maps enter analytic moments.
"""
from decompose_trial import *
from native import WORK,build as cc,has_simd
from quantitative import addon,Inheritance
from mechanics import BASE,P0,V0,JOINT,TAG,INDEX,M0,H0,I0,C0,seg,base_swing
import hashlib,ctypes as C,sys
@lru_cache(maxsize=1)
def moments():
    # Group 0 anterocranial, 1 neck, 2 torso, 3 tail, 4 unlengthened limbs, 5 shank & tarsus.
    coords=[]
    L=np.array([1.,0.,0.]);O=np.zeros(3)
    for j in range(2):coords.append((j,0,L,np.array([3.74,0.,.05]),O,None))
    coords.extend([(2,1,L,O,O,None),(3,2,L,O,O,None),(4,3,L,np.array([-.58,0.,0.]),O,None)])
    for side in ['Right','Left']:
        hip,kne,ank,mtp=[seg(side,n) for n in ['Hip','Knee','Ankle','MTP']]
        for sec,a,b,k,off in [('Thigh',hip,kne,4,O),('Shank',kne,ank,5,O),('Tarsus',ank,mtp,5,ank-kne)]:
            u=(b-a)/np.linalg.norm(b-a)
            for suffix in ['Prox','Dist']:coords.append((INDEX[side+sec+suffix],k,u,a,off,hip))
        coords.append((INDEX[side+'PesDigits'],4,L,mtp,mtp-kne,hip))
        for sec in ['Arm','Forearm','Hand']:
            j=INDEX[side+sec];coords.append((j,4,L,P0[j],O,None))
    assert sorted(c[0] for c in coords)==list(range(25))
    z=np.zeros((6,28))
    for j,k,axis,pivot,off,hip in coords:
        axial=np.outer(axis,axis);orth=np.eye(3)-axial
        delta=P0[j]-pivot
        centre=np.stack([pivot-off,axial@delta,orth@delta,off],axis=1)
        z[k,:8]+=BASE[j]*centre[:2].ravel()
        def point(sel,ref):
            co=centre[sel].copy()
            co[:,0]-=ref[sel]
            Q=co.T@co
            for r in sel:
                mat=np.stack([axial[r],orth[r]])
                Q[1:3,1:3]+=mat@V0[j]@mat.T
            return (np.triu(Q)+np.triu(Q.T,1))[np.triu_indices(4)]
        z[k,8:18]+=BASE[j]*point([0,1],O)
        if hip is not None:z[k,18:]+=BASE[j]*point([0,2],hip)
    return z
def inputs(s,t):
    w=s.w
    if not np.all((t>=0.)&(t<=s.s)):raise ValueError('split')
    leg=(seg('Right','MTP')-seg('Right','Knee'))[2]/H0
    params=[w.distal,np.exp(w.tail),BASE[:2].sum(),BASE[2],w.balance/BASE[3:].sum(),(1.-w.balance)/BASE[3],
        M0,leg,C0[0],I0,base_swing(),w.turnslope,w.turn_gain,s.a0,w.biteslope*(w.inc*w.exp_bite+1.-w.inc),
        w.biteslope*w.inc*2*w.head_eff,s.b0,w.attack,w.search,w.travel,w.basal,w.support_cost,w.injury,w.heat,
        w.maxintake,F0,90.284*(100*H0)**(-.77),H0,3.*w.shape]
    assert len(params)==29
    return arr(np.r_[params,np.zeros(7),moments().ravel(),np.expm1(t),np.expm1(s.s-t),(s.masses/w.carry)**(3.*w.shape)])
@lru_cache(maxsize=2)
def direct_lib(vector):
    def read(n):return (ROOT/'src'/n).read_text('utf8')
    txt=read('individuals.c')
    lo=txt.index('static inline void interpolate(');hi=txt.index('API void evaluate_bodies(')
    text='\n'.join([read('draws.h'),txt[:lo],read('direct.h'),txt[hi:],read('quantitative.c')])
    path=WORK/('direct_'+hashlib.sha256(text.encode()).hexdigest()[:12]+'.c')
    WORK.mkdir(exist_ok=True,parents=True)
    if not path.exists():path.write_bytes(text.encode())
    sim=C.CDLL(str(cc(vector,path)))
    old=addon(vector).quantitative
    sim.quantitative.argtypes=old.argtypes;sim.quantitative.restype=old.restype
    sim.evaluate_bodies.argtypes=[C.c_void_p]*5;sim.evaluate_bodies.restype=None
    return sim
class Analytic(Individuals):
    def __init__(self,s,t,vector=None):
        if vector is None:vector=has_simd()
        self.w=s.w;self.food=s.m.food;self.vector=vector;self.m=s.m
        self.box=COARSE;self.shape=(3,3,3);self.bounds=arr(self.box.bounds()[:3])
        self.width=s.n*2+8;self.table=inputs(s,t)
        m=self.m
        self.params=arr(np.r_[m.growth.ravel(),m.src,m.k,m.T[3].T.ravel()])
        self.dll=direct_lib(vector)
    def evaluate(self,x,interpolation='native'):
        if interpolation!='native':raise NotImplementedError
        return super().evaluate(x)
def direct(s,t,vector=None):
    m=Analytic(s,t,vector);q=Quantitative(m);q.dll=m.dll
    return q
def audit(n=1000):
    from design import envelope
    rng=np.random.default_rng(126920224)
    rows=[]
    for j,w in enumerate([BASELINE]+envelope(3,85441262)):
        for style in ['ends','log']:
            a=Factorization(basis(w,designs()[style]))
            for k,t in enumerate([a.t,a.bounds('local').lower,a.bounds('label').upper]):
                q=direct(a,t)
                lo,hi=q.m.bounds.T
                y=np.vstack([np.zeros((1,3)),rng.uniform(lo,hi,(n,3)),lo,hi])
                dense=a.evaluate(y,t)
                for vector in ([False,True] if has_simd() else [False]):
                    calc=direct(a,t,vector).m.evaluate(y)
                    delta=abs(calc-dense)
                    diff=(delta/np.maximum(abs(dense),1.e-12))
                    err=diff.max()
                    if err>1.e-10:raise ValueError((j,style,k,vector,err,np.unravel_index(diff.argmax(),diff.shape)))
                    rows.append(dict(case=j,spectrum=style,split=k,vector=int(vector),n=len(y),absolute=delta.max(),relative=err))
    return pd.DataFrame(rows)
def example():
    a=Factorization(basis(BASELINE,designs()['log']))
    q=direct(a,a.t)
    z=Scheme();p=q.initial(100,934752,z);seq=forcing(q.m,.73,4480)
    start=perf_counter();t=q.travel(p,seq,[1,280,4480],100,94312,z)
    print(t.work,t.end.n,t.obs[:,:4],perf_counter()-start)
if __name__=='__main__':
    print(audit(150).max().to_string());example()