"""Support of every point in a hand for every permitted contact angle."""
from transfer_shape import *
from shaft_effort import *
BOOK=128
TLIM=float(np.sqrt(1/.4**2-1.))
def preamble():
    hdr=(f'#define BOOK {BOOK}\n#define TLIM {TLIM:.17g}\n#define NV {len(hand()[0])}\n'
          +f'#define NFACE {len(hull("basis"))}\n')
    s=(ROOT/'src/types.h').read_text()+'\n'+hdr
    return s+(ROOT/'src/handsweep.h').read_text()+'\n'
@lru_cache
def generate(dev):
    if dev:return gpu(preamble(),['sweep_support'])[0]
    f=cpu(preamble()).sweep_support;f.restype=None
    return f
@lru_cache
def connected_edges():
    # A 3D hull edge spanning different fingers or missing triangles is not a contact.
    v,t,c,g=arm.bones()[2];vh,ix=hand()
    index=np.full(len(v),-1,int);index[ix]=np.arange(len(ix))
    adj=np.zeros((len(ix),len(ix)),'u1')
    for i in range(3):
        a=index[t[:,i]]
        b=index[t[:,(i+1)%3]]
        m=(a>=0)&(b>=0)
        adj[a[m],b[m]]=1;adj[b[m],a[m]]=1
    assert not ((vh[:,3,None]!=vh[None,:,3])&(adj>0)).any()
    return adj
def surface_bank(vec,dev):
    xp=cp if dev else np
    f=generate(dev)
    u,h=[xp.asarray(q,order='C') for q in (vec,hand()[0])]
    n=len(u)
    ids=xp.full((BOOK+1,n),-1,'i4');cuts=xp.full((BOOK,n),TLIM,'d');flaw=xp.zeros(n)
    if dev:
        for j in range(0,n,8192):
            count=min(8192,n-j)
            f(((count+127)//128,),(128,),(u[j:],h,ids[:,j:],cuts[:,j:],flaw[j:],np.int32(n),np.int32(count)))
    else:f(ptr(u),ptr(h),ptr(ids),ptr(cuts),ptr(flaw),ct.c_int(n),ct.c_int(n))
    assert int(ids[0].max())<=BOOK and float(flaw.max())<1.e-12,(int(ids[0].max()),float(flaw.max()))
    size=int(ids[0].max())
    return xp.ascontiguousarray(ids[:size+1]),xp.ascontiguousarray(cuts[:size])
def weights(inpt):
    c=inpt[1];idx=inpt[0]
    e=np.vstack([c,np.full((1,c.shape[1]),TLIM)])
    return np.r_[idx[0].mean(),idx[0].min(),idx[0].max(),np.diff(e,axis=0).min()]
def inspect():
    BW2.mkdir(exist_ok=True,parents=True)
    seed=np.random.default_rng(83839716)
    start=perf_counter();logs=[]
    for name in ('basis','shift'):
        vec=geometry(name)[0]
        ids,cut=surface_bank(vec,True)
        t=perf_counter()
        k=seed.integers(len(vec),size=4096)
        e,l=surface_bank(vec[k],False)
        np.testing.assert_array_equal(e,ids[:len(e),k].get())
        np.testing.assert_array_equal(l,cut[:len(l),k].get())
        i1,c=ids.get(),cut.get()
        stats=weights((i1,c))
        assert stats[-1]>=-1.e-12
        err=0.;count=0;skip=0
        # 262,144 independent support evaluations, including every breakpoint for these postures.
        direction=seed.uniform(-TLIM,TLIM,(len(k),64))
        for j in range(0,len(k),32):
            ix=k[j:j+32]
            r=np.transpose(vec[ix,6:15].reshape(-1,3,3),(0,2,1))
            s=direction[j:j+32]
            u=np.concatenate([s,c[:,ix].T],axis=1)
            test=(r[:,:,1,None]+u[:,None,:]*r[:,:,2,None])
            support0=np.max(hand()[0][:,:3]@test,axis=1)
            pick=(c[:,ix,None]<u).sum(0)-1
            pick=np.clip(pick,0,i1[0,ix,None]-1)
            v=i1[pick+1,ix[:,None]]
            predicted=np.sum(hand()[0][v,:3]*test.transpose(0,2,1),axis=2)
            err=max(err,float(abs(support0-predicted).max()))
            count+=u.size
        assert err<1.e-10
        a=dict(name=name,exposure=len(vec),mean=stats[0],minimum=int(stats[1]),maximum=int(stats[2]),
              cpu=len(k),independent=count,error=err,elapsed=t-start)
        print(a,flush=True);logs.append(a);start=perf_counter()
    dump(BW2/'exposed.csv',logs)
    print('real edges',connected_edges().sum()//2)
if __name__=='__main__':inspect()