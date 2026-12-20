"""CS3. Independently selectable adult-shape, allocation and load laws."""
from exchange import *
import head_shapes as hs
from moments import real,cpu,ct,ptr
from community import Simulator,shape_files,KERNELS
from functools import lru_cache
from cranial_audit import PATH
from scipy.stats import qmc
from dataclasses import replace
import sys
WIDE=PATH/'evolution'
LAW=('square','blind','linear','mixed','affine','cube')
SITE=('median','single','paired')
HEAD_GROUP={'width':[1],'neck':[13,14],'arms':[3,4,5,6],'updating':[19,20,24]}
HEAD_GROUP['remainder']=sorted(set(range(26))-set(sum(HEAD_GROUP.values(),[])))
assert sorted(sum(HEAD_GROUP.values(),[]))==list(range(26))
CONTROL=dict(median='bridge',law='dose',gain='niche',work='action',wear='gait')
def settings_h(law,mode,gain=1.,work=1.,wear=1.):
    return dict(bridge=float(SITE.index(mode)+1),dose=float(LAW.index(law)+1),niche=gain,action=work,gait=wear)
@lru_cache(maxsize=1)
def costs():
    d=pd.read_csv(PATH/'profiles.csv').iloc[:6]
    assert (d.specimen=='BHI 3033').all()
    assert d.tooth.tolist()==['l m3','l m4','l m5','r m3','r m4','r m5']
    return d[['a'+str(z) for z in range(1,38,6)]].to_numpy()*(d.label_arm/d.stored_M).to_numpy()[:,None]
def constants():
    def declare(name,data):
        def body(a):return real(a) if np.isscalar(a) else '{'+','.join(map(body,a))+'}'
        return 'CS_CONST R '+name+''.join('['+str(v)+']' for v in data.shape)+'='+body(data)+';\n'
    w,y=hs.ingredients()
    return ('#ifdef __CUDACC__\n#define CS_CONST __device__ __constant__\n#else\n#define CS_CONST static const\n#endif\n'
           +declare('load_curve',costs())+declare('fractional',w)+declare('residual2',y))
def source_h():
    txt=rewrite(program(('assay.h','arena.h','ledger.h','snapshot.h'),False,24,64,8))
    for k in CONTROL.values():assert txt.count('C_'+k.upper())==1
    def change_code(pattern,repl):
        nonlocal txt
        assert txt.count(pattern)==1,(pattern,txt.count(pattern))
        txt=txt.replace(pattern,repl)
    head=constants()+(ROOT/'src/cranial.h').read_text(encoding='utf-8')
    change_code('INLINE Jaw tooth(Body b,Life l,Herb v,const R *p){',head+'''
INLINE Jaw tooth(Body b,Life l,Herb v,const R *p,U word,R load_factor){
 b.bite*=load_factor;
''')
    change_code('j.pressure=pressure(b,j.depth);','j.pressure=penetration(b,j.depth,p,word,load_factor);')
    change_code('j.wear=p[C_TOOTH]', 'if(p[C_GAIT]>.5)stress*=load_factor;\n j.wear=p[C_TOOTH]')
    change_code('Jaw bite=tooth(b,l,v,p);','''R factor=change(b.b,p);
 U selector=(p[C_BRIDGE]==1.?0u:blocks(s,106+8*t).a);
 Jaw bite=tooth(b,l,v,p,selector,factor);''')
    change_code('w.work+=r(.012)*l.base*(r(1.)+sq(b.b));','w.work+=r(.012)*l.base*(r(1.)+sq(b.b)*(p[C_ACTION]>.5?factor:1.));')
    return txt
@lru_cache(maxsize=2)
def compiled(device):
    txt=source_h()
    names=KERNELS+['cranial_test']
    if device:return dict(zip(names,gpu(txt,names)))
    lib=cpu(txt,True)
    v={k:getattr(lib,k) for k in names}
    for f in v.values():f.restype=None
    return v
class Skull(Simulator):
    def __init__(self,device=True):
        self.cells=tuple(KEYS);self.turns=24;self.cap=64;self.case='trunk';self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=compiled(device)
        self.geo=shape_files(self.case,device,False);self.sync()
def direct(x):
    b,th,s,cl,depth,reg,scale,sites,pair,slot=x.T
    qfac=hs.ingredients()
    mag=np.choose(reg.astype(int)-1,[b*b,1.,b,hs.affine(b,.5,*qfac),hs.affine(b,0.,*qfac),b**3])
    d=depth/(s*cl)
    # Direct pressure from S2 curves, without using the compiled cost directory.
    _,_,raw,_,_=hs.extract()
    knots=np.arange(1,38,6)
    A=np.array([[r['a'+str(k)] for k in knots] for r in raw[:6]])
    Anew=np.array([np.interp(d,knots,v) for v in A]).T
    med=np.interp(d,knots,np.median(A,axis=0))
    M=np.array([r['stored_M'] for r in raw[:6]])
    L=np.array([r['label_arm'] for r in raw[:6]])
    F=M/L
    a=np.array([0,1,3,4])[pair.astype(int)];k=a+slot.astype(int);ix=np.arange(len(x))
    i=a+1-slot.astype(int)
    active=Anew[ix,k]/F[k]
    dual=active+Anew[ix,i]/F[i]
    press=(mag*scale/th**2)*np.select([sites==1,sites==2],[16023.312957/med,1/active],1/dual)
    return np.column_stack([mag,press,mag*scale*an.F0*s*s])
def test_math():
    WIDE.mkdir(exist_ok=True,parents=True)
    u=qmc.Sobol(10,seed=6825501).random_base2(17)
    x=u.copy()
    x[:,:4]=np.exp(u[:,:4]*[.52,.64,2.36/3.,.76]+[-.27,-.32,-1.61/3,-.38])
    x[:,4]=1.+70.*u[:,4]
    x[:,5]=np.floor(6.*u[:,5])+1.
    x[:,6]=.6+u[:,6]*1.7
    x[:,7]=np.floor(3.*u[:,7])+1.
    x[:,8:]=np.floor(u[:,8:]*[4,2])
    design=np.array(list(product(range(1,7),[25,19,1,37],range(1,4),range(4),range(2))))
    N=len(design)
    x[:N]=1.
    x[:N,[5,4,7,8,9]]=design
    p=direct(x)
    values=[]
    for dev in [True,False]:
        t=perf_counter()
        s=Skull(dev)
        a=s.xp.asarray(x);b=s.xp.empty_like(s.xp.asarray(p))
        s.call('cranial_test',len(x),a,b)
        q=s.host(b)
        e=abs(q/p-1.).max(0)
        assert e.max()<2.e-12, e
        values.append(dict(n=len(q),error=e.tolist(),device=dev,seconds=perf_counter()-t))
        if dev:
            for force,d0 in product(range(1,7),range(1,38,6)):
                vals=design[:,1]==d0
                if not vals.any():continue
                p2=np.array([v for v,h in zip(q[:N,1],design) if h[0]==force and h[1]==d0 and h[2]==2]).reshape(4,2)
                p3=np.array([v for v,h in zip(q[:N,1],design) if h[0]==force and h[1]==d0 and h[2]==3]).reshape(4,2)
                assert np.allclose(p3[:,0],1./(1./p2).sum(1),rtol=1.e-12)
                assert np.array_equal(p3[:,0],p3[:,1])
    print(values,flush=True)
    put(WIDE/'force_check.json',dict(test=values,anchors=N,sha=hashlib.sha256(source_h().encode()).hexdigest()))
if __name__=='__main__':test_math()