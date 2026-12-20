"""BP2. Insert a secondary bite admissibility test into BG, BH or BN."""
import bite_space as bs
from jaw_test import constants
from moments import real,cpu,gpu,cp,ptr,ct,source
from lineage import *
from assay import Assay
from scipy.stats import qmc
def generated():
    header='#ifdef __CUDACC__\n#define JCONST __device__ __constant__\n#else\n#define JCONST static const\n#endif\n'
    def add(key,array):
        dim=''.join('['+str(n)+']' for n in array.shape)
        def rule(v):return real(v) if np.isscalar(v) else '{'+','.join(map(rule,v))+'}'
        return 'JCONST R '+key+dim+'='+rule(array)+';\n'
    p=bs.TEETH[bs.SETS[15]]
    cap=np.cos(bs.BENDS[:,0])
    data=[]
    for bends in bs.BENDS:
        for v in np.linspace(-bends[1],bends[1],21):
            z=bs.D0+bs.D1*np.exp(1j*(bs.THETA+v))
            beta=bs.R0+np.angle(z)
            data.append([abs(z),np.cos(beta),np.sin(beta),np.cos(v-beta),np.sin(v-beta)])
    return constants()+header+add('jawlink',np.array(data))+add('dental',p)+add('jawlim',cap)
def build_code(single=False,turns=24,c=64,d=8,headers0=('assay.h',)):
    assert not single
    text=source(ASSEMBLY+('randomeco.h','animal.h','folded.h','behaviour.h')+headers0,single,headers(turns,c,d,generated()))
    assert text.count('C_EARLY')==1
    def one(a,b):
        nonlocal text
        if text.count(a)!=1:raise KeyError(a)
        text=text.replace(a,b)
    one('R kg,cx','R rh,kg,cx')
    one('q.kg=M0*mass;','q.rh=rh;q.kg=M0*mass;')
    one('w.pose=slot;','''w.pose=slot;
      if(w.score>0. && p[C_EARLY]>.5){
          int dental_id;
          if(!bite_check(gap,drop,b.nl,b.rh,(int)p[C_EARLY],&dental_id)){
              w.score=0.;w.pose=-1;
          }
      }''')
    return text
class Tested(Assay):
    def __init__(self,case,turns=24,device=True):
        self.dt=np.float64;self.case=case;self.turns=turns;self.device=device
        q=build_code(turns=turns)
        self.items=object_args(case,self.dt)
        if device:
            self.k,=gpu(q,['assay'])
            self.table=list(map(cp.asarray,self.items));sync()
        else:
            self.lib=cpu(q,True)
            self.k=self.lib.assay;self.k.restype=None
            self.table=[ptr(t) for t in self.items]
def truth(inp,code):
    x,y,nl,h,mode=inp.T
    mode=int(mode[0])-1
    n=code>=0
    use=code[n]
    j=use//30;k=use//2%15;sign=2*(use%2)-1
    tooth=bs.SETS[15][k]
    t=bs.TEETH[tooth]*np.c_[np.ones(n.sum()),h[n]]
    w=bs.BENDS[mode]
    elbow=np.linspace(-w[1],w[1],21)[j]
    q=bs.D0+bs.D1*np.exp(1j*(bs.THETA+elbow))
    z=(x[n]-bs.Q[0,0])+1j*(-y[n]-bs.Q[0,1])
    r=abs(q)*nl[n];c=np.linalg.norm(t,axis=1)
    u=sign*np.arccos(np.clip((abs(z)**2-r*r-c*c)/(2*r*c),-1.,1.))
    t0=np.angle(z/(r+c*np.exp(1j*u)))-np.angle(q)
    delta0=bs.angle(t0-bs.R0)
    delta2=bs.angle(u+np.angle(q)-bs.THETA-elbow-bs.rad(t)+bs.R1)
    assert np.max(abs(delta0))<=w[0]+1.e-12 and np.max(abs(delta2))<=w[2]+1.e-12
    back=bs.forward(np.c_[tooth,delta0,elbow,delta2],nl[n],h[n])
    return float(abs(back-np.c_[x[n],-y[n]]).max())
def test_dense():
    from hand_test import environments,trial_rows
    table=[]
    bs.BP.mkdir(parents=True,exist_ok=True)
    y=qmc.Sobol(4,seed=8736111).random_base2(17)*[2.8,1.7,.475,.57]+[.01,-.54,.79,.75]
    code=build_code()
    a=cpu(code)
    b,=gpu(code,['bite_checks']);a.bite_checks.restype=None
    for j,q in enumerate(bs.BENDS):
        x=np.c_[y,np.full(len(y),j+1)]
        key=np.empty(len(x),'i4')
        ans=cp.empty(len(x),'i4')
        a.bite_checks(ptr(x),ptr(key),ct.c_int(len(key)))
        b(((len(x)+127)//128,),(128,),(cp.asarray(x),ans,np.int32(len(key))))
        np.testing.assert_array_equal(key,ans.get())
        residue=truth(x,key)
        assert residue<2.e-12
        hit,_=bs.solve(*y[:4096].T,q,bs.SETS[15],np.linspace(-q[1],q[1],21))
        np.testing.assert_array_equal(hit,key[:4096]>=0)
        table.append(dict(mode=j+1,triples=len(x),admit=int(sum(key>=0)),independent=len(hit),max_error=residue))
    u=Tested('trunk');v=Assay('trunk',single=False)
    w=trial_rows(environments(377581)[:3],1,5012,128)
    b,_=v.trial(w,128)
    c,_=u.trial(w,128)
    np.testing.assert_array_equal(b,c)
    print('identity',b.shape,table)
    dump(bs.BP/'operator.csv',table)
if __name__=='__main__':test_dense()
