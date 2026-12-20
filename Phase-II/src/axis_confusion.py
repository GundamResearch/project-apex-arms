"""CO4. Exclude a single fixed axis for two prescribed loads by work or shoulder space.
All basis coefficients enclose decimals. No judgment depends on a sampled ray.
"""
from reach_pair import *
from shoulder_certificate import JG,MOVE,verify_geometry
import bone_envelope as env
from decimal import Decimal
import sys
SAVE=JG/'decision'
def clear(precision):
    wh.ctx.prec=precision
    from steer_arm import basis_ball
    basis_ball.cache_clear()
    verify_geometry()
@lru_cache
def shortlist():
    path=SAVE/'opponents.npy';assert sha(path)==get(path.with_suffix('.json'))['sha']
    r=np.load(path,allow_pickle=False)
    assert r.dtype=='i8' and r.shape[1]==8
    av,af,bv,bf=env.side(env.compact(arm.source_default()),True)
    def material(x,f,j):
        i=r[:,j];w=r[:,2+3*j:5+3*j]
        assert i.min()>=0 and i.max()<len(f)
        assert w.min()>=0 and w.max()<=env.SCALE and (w.sum(1)==env.SCALE).all()
        return np.sum(x[f[i]]*w[:,:,None],axis=1)
    # Normative coordinates in nanometres times 1e8. Girdle frame reflected.
    return material(av*1000,af,0),material(bv,bf,1)
class Obstruct(Pair):
    def __init__(self,light,heavy,spacing='10',ratio='1.025',move=MOVE):
        assert Fraction(str(light))==Fraction(light) and Fraction(str(heavy))==Fraction(heavy)
        super().__init__(light,heavy,squeeze=ratio)
        self.low=Pair(1,light)
        self.passages=0;self.spacing=val(spacing)/1000
        self.params.update(clearance=spacing,shift_nm=move)
        self.seq=[];self.fails=0
        self.ux,self.uy=shortlist()
        self.shift=np.array(move,'i8')
        assert abs(self.shift).max()<=10000000 and self.shift[1]==0
        self.uy=self.uy-self.shift*env.SCALE
        self.rx=self.ux.astype(float);self.ry=self.uy.astype(float)
        self.scale=10**9*env.SCALE
    def hits(self,a,t):
        T=rot(a,t)
        M=np.array([fl(T(x)) for x in [(A(1),A(0),A(0)),Y,Z]])
        # Heuristic only. The following material pair is checked with arb.
        d=self.rx@M-self.ry;u=np.einsum('ij,ij->i',d,d)
        j=int(u.argmin())
        if float(u[j])>(float(self.spacing.upper())*self.scale*1.0001)**2:return False
        def point(z):return tuple(A(int(x))/self.scale for x in z)
        r=add(T(point(self.ux[j])),neg(point(self.uy[j])))
        # 1 nm more than covers the difference between the exact decimal pin
        # and the grid point in the original source (see verify_geometry).
        if dot(r,r)<(self.spacing-val('1e-9'))**2:
            self.seq.append(j);return True
        return False
    def try_axis(self,d,q,i=None,ts=None,alpha=False):
        state,i,ts,alpha=super().try_axis(d,q,i,ts,alpha)
        if state!='ambiguous':return state,i,ts,alpha
        if float(d.rad())+abs(float(d.upper()))*float(q.rad())>.03:
            return state,i,ts,alpha
        # Contract the low-mass *contact* angle using the entire hand.
        a=ball_axis(d,q)
        if self.hits(a,ts):return 'joint',i,ts,alpha
        # alpha implies that a material point's y over [0,u]
        # never exceeds max{y(0),y(u)}. Exclude early roots first.
        k=A(0)
        for trial in (54,48,39,25):
            x=rad(trial);v=rot(a,-x)(Y)
            if self.o[1]+dot(self.a,v)+integer_hull(v)<self.small:
                k=x;break
        r=interval(k,self.stop);j=None
        for _ in range(7):
            h=exposed(j,rot(a,-r)(self.n))
            r=self.low.feasible(a,r,h)
            if r is None:
                self.fails+=1
                return 'support',i,ts,alpha
            if h==j:break
            j=h
        # For every remaining candidate stroke, the following common angle
        # must have been traversed. First try the bound, then the contact itself.
        t=r.lower()
        if (t>0 and self.hits(a,t)) or self.hits(a,r):
            return 'joint',i,ts,alpha
        return state,i,ts,alpha
def show(k,lo,hi,prec=112,verbose=10000,mode='prove',**kw):
    clear(prec)
    f=SAVE/(k+'_'+str(prec))
    p=Obstruct(lo,hi,**kw)
    check=None if mode!='review' else zlib.decompress(f.with_suffix('.bin').read_bytes())
    a,tr=prove(p,verbose=verbose,check=check,maxlevel=60,cap=600000)
    a.update(low_fail=p.fails,blocked=len(p.seq),distinct=len(set(p.seq)),choices=get(SAVE/'opponents.json')['sha'])
    if not a['unresolved']:
        if mode=='review':
            assert get(f.with_suffix('.json'))['blocked']==len(p.seq)
            np.testing.assert_array_equal(np.load(f.with_suffix('.npy')),p.seq)
        else:
            f.with_suffix('.bin').write_bytes(zlib.compress(tr,9))
            np.save(f.with_suffix('.npy'),np.array(p.seq,'i4'),allow_pickle=False)
        a.update(trace=sha(f.with_suffix('.bin')),proof_material=sha(f.with_suffix('.npy')))
        if mode!='review':put(f.with_suffix('.json'),a)
    else:put(SAVE/(f.stem+'_pending.json'),a)
    print(k,lo,hi,prec,a['nodes'],a['leaves'],a['blocked'],a['low_fail'],a['depth'],a['unresolved'][:1],round(a['seconds'],2),flush=True)
    return a
if __name__=='__main__':
    for k,lo,hi in [('cross1',30,75),('cross2',67,80)]:
        show(k,lo,hi)
