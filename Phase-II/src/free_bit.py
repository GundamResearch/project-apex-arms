"""CP2k. Exact arbitrary encoders on one inherited coordinate with a mass-aware decoder."""
from equal_codes import *
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import native,sys
FREE=Z/'free'
def library(v=True):
    if v:assert native.has_simd()
    so=native.build(v,ROOT/'src/free_bit.c')
    f=ct.CDLL(str(so)).unrestricted
    f.argtypes=[ct.c_void_p]*2+[ct.c_int]*5+[ct.c_void_p]
    f.restype=ct.c_int
    info=dict(vector=v,sha=sha(so))
    if os.name=='nt' and v:
        import capstone as cs,pefile
        pe=pefile.PE(str(so));j=next(i for i in pe.DIRECTORY_ENTRY_EXPORT.symbols if i.name==b'unrestricted')
        s=cs.Cs(cs.CS_ARCH_X86,cs.CS_MODE_64)
        lines=[(z.address,z.mnemonic,z.op_str) for z in s.disasm(pe.get_data(j.address,12600),j.address)]
        pe.close()
        k=next(i for i,(a,b,c) in enumerate(lines) if b=='ret')
        body=lines[:k+1]
        stat=Counter(b for a,b,c in body if 'zmm' in c)
        if not stat['vpmaxsw']: # Compiler may place the return before interior branch targets.
            body=lines[:max(i for i,(a,b,c) in enumerate(lines) if b=='vpmaxsw')+9]
            stat=Counter(b for a,b,c in body if 'zmm' in c)
        assert stat['vpmaxsw']>=2 and stat['vpaddw']>0 and stat['vpsubw']>0
        info['zmm']=dict(stat)
        (FREE/'vector.txt').write_text('\n'.join(f'{a:06x}  {b}  {c}' for a,b,c in body),encoding='ascii')
    return f,info
from collections import Counter
def compact(x,reduce=True):
    n=len(x);assert x.shape==(n,6,41) and 6<=n<=29 and x.min()>=0 and x.max()<=29
    out=[];offset=[0]
    for z in x.transpose(1,2,0):
        if reduce:
            w=np.unique(z,axis=0)
            # Delete duplicates and coordinatewise dominated commands. No sum of nonnegative weights can improve.
            z=w[~np.any(np.all(w[None]>=w[:,None],axis=-1)&~np.eye(len(w),dtype=bool),axis=1)]
        assert len(z)>0
        out.extend(z);offset.append(len(out))
    return np.ascontiguousarray(np.stack(out,axis=1),dtype='i2'),np.array(offset,'i4')
def assess(x,mask):
    g=np.r_[0:len(x)]
    a=(mask>>g)&1
    assert a[0]==0 and mask<2**len(x)
    choices=[];value=0
    for k in range(2):
        r=x[a==k].sum(0);u=np.argmax(r,axis=1)
        value+=r[np.arange(6),u].sum()
        choices.extend(list(map(int,u-20)))
    return int(value),int((a[1:]!=a[:-1]).sum()),choices
def binary(x):
    # Best prefix including empty and constant. Reverse the coding to anchor the 1st level at zero.
    n=len(x)
    vals=np.r_[np.zeros_like(x[:1]),x.cumsum(0)]
    arr=(vals.max(-1)+(vals[-1]-vals).max(-1)).sum(-1)
    b=arr.max()
    return int(b),0 if arr[-1]==b else (1<<n)-(1<<int(arr.argmax()))
def solve(x,f,pool,workers,reduce=True):
    n=len(x);z,u=compact(x,reduce)
    start,candidate=binary(x)
    assert assess(x,candidate)[0]==start
    goal=1<<(n-6)
    workers=min(workers,goal)
    t=perf_counter()
    def portion(h):
        left,right=h*goal//workers,(h+1)*goal//workers
        arr=np.zeros(4,'i4')
        checks=f(z.ctypes.data,u.ctypes.data,n,left,right,start,candidate,arr.ctypes.data)
        assert checks==32*(right-left)
        return arr.tolist()
    a=list(pool.map(portion,range(workers))) if workers>1 else [portion(0)]
    elapsed=perf_counter()-t
    optimum=max(r[0] for r in a)
    w=min(((r[3],r[1]) for r in a if r[0]==optimum and r[2]>0))
    count=sum(r[2] for r in a if r[0]==optimum)
    val,ch,choice=assess(x,w[1]);assert (val,ch)==(optimum,w[0])
    upper=0
    for i,j in zip(u,u[1:]):
        s=z[:,i:j].astype(int)
        upper+=np.maximum(s[:,:,None],s[:,None,:]).sum(0).max()
    assert optimum<=upper and count>0 and count<=(1<<(n-1))
    return dict(n=n,score=optimum,cuts=ch,contiguous=start,independent=int(upper),ties=int(count),mask=w[1],
        code=bin(w[1])[2:].zfill(n)[::-1],choices=' '.join(map(str,choice)),trials=goal*32,seconds=elapsed,options=z.shape[1])
def direct(x):
    n=len(x);m=1<<(n-1)
    assert n<=15
    a=(np.arange(m)[:,None]*2>>np.arange(n))&1
    y=a@x.reshape(n,-1);t=x.reshape(n,-1).sum(0)-y
    scores=y.reshape(m,6,41).max(-1).sum(1)+t.reshape(m,6,41).max(-1).sum(1)
    ok=scores==scores.max()
    trans=np.count_nonzero(np.diff(a,axis=1),axis=1)
    return int(scores.max()),int(ok.sum()),int(trans[ok].min())
def validate():
    FREE.mkdir(exist_ok=True,parents=True)
    fun,meta=library();second,smeta=library(False)
    b,df,j=panel();rng=np.random.Generator(np.random.Philox(82125409))
    job=int(os.getenv('APEX_JOBS','8'))
    checks=[]
    with ThreadPoolExecutor(job) as pool:
        for i in range(42):
            n=6+i%9
            if i%4==0:x=rng.integers(0,30,size=(n,6,41))
            elif i%4==1:x=np.full((n,6,41),20)
            else:x=b[int(rng.integers(450))].sum(i%2)[:n]
            target=direct(x)
            for f,reduce in ((fun,True),(fun,False),(second,True)):
                u=solve(x,f,pool,job,reduce)
                assert (u['score'],u['ties'],u['cuts'])==target
            checks.append(target)
        print(meta,len(checks),flush=True)
        benchmarks=[]
        for k in (1,0):
            x=b[j].sum(k)
            for reduced in [True,False]:
                v=solve(x,fun,pool,job,reduced);print(j,v,flush=True);benchmarks.append(v)
                if reduced:first=v
                else:assert all(first[k]==v[k] for k in ['score','cuts','ties','mask','contiguous','independent'])
    put(FREE/'validate.json',dict(vector=meta,scalar=smeta,checks=checks,bench=benchmarks,
        source={k:sha(ROOT/'src'/k) for k in ['free_bit.py','free_bit.c']}))
if __name__=='__main__':validate()
