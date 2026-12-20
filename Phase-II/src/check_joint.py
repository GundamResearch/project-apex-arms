"""Independent CP2m and n audits."""
from wrist import *
import native,ctypes as ct
from concurrent.futures import ThreadPoolExecutor
def auditfun():
    assert native.has_simd()
    so=native.build(True,ROOT/'src/check_joint.c')
    f=ct.CDLL(str(so)).reject
    f.restype=ct.c_int;f.argtypes=[ct.c_void_p]+[ct.c_int]*4+[ct.c_void_p]
    def check(x,v,found):
        z=np.ascontiguousarray(x.transpose(1,2,0),dtype='u1')
        m,k,n=z.shape
        assert x.dtype==bool and (n<=609 and k<=81 and m<=6)
        a=np.zeros(3,'i8')
        r=f(z.ctypes.data,n,m,k,v,a.ctypes.data)
        assert (r>=v if found else r==0),(z.shape,r,v,found)
        return list(map(int,a))
    return check,sha(so)
def full():
    check,sig=auditfun()
    gen=np.random.Generator(np.random.Philox(9710140))
    tests=0
    for i in range(68):
        n=1+i%10;u=gen.random((n,1+i%6,1+i%11))<gen.uniform(.1,1.)
        h=np.arange(1<<(n-1))[:,None]>>np.arange(n)&1
        hits=(h@u.reshape(n,-1)).reshape(-1,*u.shape[1:])
        target=int((hits.max(2)+(u.sum(0)-hits).max(2)).sum(1).max())
        if target:check(u,target,True)
        check(u,target+1,False)
        tests+=1
    b,d,j=panel();r=get(BOTH/'all.json')
    def one(i):
        x=b[i].reshape(609,6,41)
        config=np.asarray(r[i]['choices'])
        v=int(r[i]['value'])
        # Independent lower check using direct table lookups.
        a=x[:,np.arange(6),config[0]].sum(1);h=x[:,np.arange(6),config[1]].sum(1)
        assert int(np.maximum(a,h).sum())==v
        fail=check(x,v+1,False)
        verified=check(x,v,True) if v else [0]*3
        assert fail[-1]==r[i]['independent']
        return dict(condition=i,bound=v,improve_pairs=fail[0],improve_nodes=fail[1],match_pairs=verified[0],match_nodes=verified[1])
    t=perf_counter();n=int(os.getenv('APEX_JOBS','8'))
    with ThreadPoolExecutor(n) as service:
        rows=list(service.map(one,range(len(r))))
    out=pd.DataFrame(rows)
    out.to_csv(BOTH/'certificate.csv',index=False)
    meta=dict(small=tests,panels=len(out),cpu_seconds_elapsed=perf_counter()-t,threads=n,vector=sig,
        upper_pairs=int(out.improve_pairs.sum()),lower_pairs=int(out.match_pairs.sum()),illustration=rows[j])
    put(BOTH/'check.json',meta)
    print(meta,flush=True)
if __name__=='__main__':full()
