"""BP5. Sweep the lower jaw and terminate at a bracketed tooth intersection."""
from occlusion import *
import moments as mo
CS=bs.BP/'chord'
def amended(text):
    first=text.index('INLINE int path_check(')
    last=text.index('INLINE Guard articulation(')
    a=text[:first]+(mo.SOURCE/'chord.h').read_text()+text[last:]
    assert a.count('int level,tooth,bend,side,lowtooth,lower;')==1
    a=a.replace('int level,tooth,bend,side,lowtooth,lower;','int level,tooth,bend,side,lowtooth;R lower;')
    a=a.replace('int grade=1,k=-1,n=-1;','int grade=1,n=-1;R k=-1.;')
    return a
def option(plan):
    x,y,z,a=split(plan)
    return define(plan)+''.join('#define '+key+' '+real(v)+'\n' for key,v in dict(FIRST_GAPE=a[0],DELTA_GAPE=a[1]-a[0],ARM_RADIUS=max(np.linalg.norm(z,axis=1))+1.e-7).items())
def build(plan):
    return amended(source(('occlusion.h',),False,option(plan)))
@lru_cache(maxsize=12)
def kernel(plan,device=True):
    code=build(plan)
    if device:return gpu(code,['articulate'])[0]
    lib=cpu(code)
    lib.articulate.restype=None
    return lib.articulate
def trial(v,mode=2,pad=0.,setup=BASE,device=True):
    x=np.ascontiguousarray(v,dtype='d');f=kernel(setup,device)
    if device:
        a=cp.asarray(x);z=cp.empty_like(a)
        f(((len(a)+127)//128,),(128,),(a,np.int32(mode),z,cp.asarray([pad],dtype='d'),np.int32(len(a))))
        return z.get()
    y=np.empty_like(x)
    extra=np.array([pad],dtype='d')
    f(ptr(x),ct.c_int(mode),ptr(y),ptr(extra),ct.c_int(len(x)))
    return y
def spot():
    v=ledger('broad')['query'][::19]
    for delta in [4,2,1,.5,.25]:
        setup=('spot',0.,0.,63,delta)
        t=perf_counter()
        y=trial(v,3,0.,setup)
        a=trial(v[:400],3,0.,setup,False)
        b=y[:400]
        print(delta,len(y),np.bincount(y[:,0].astype(int),minlength=6),np.max(abs(a-b)),round(perf_counter()-t,2),flush=True)
        np.testing.assert_allclose(a,b,atol=1.e-9,rtol=1.e-9)
if __name__=='__main__':spot()
