"""All 29-choose-21 phenotype sets in a common codebook. No stochastic sampling in the extrema."""
from equal_codes import *
from device_log import cp,sync,Meter,model
import hashlib
CUDA=r"""
extern "C" __global__ void equal(const unsigned *sel,const int n,const int *allocated,const unsigned *bits,const int *start,const int m,short *d,short *a){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    unsigned keys=sel[i];
    int known=0;
    #pragma unroll
    for(int j=0;j<29;j++) known+=allocated[j]*int((keys>>j)&1);
    int u=0;
    for(int j=0;j<m;j++){
        int best=0;
        for(int h=start[j];h<start[j+1];h++)
           best=max(best,__popc(keys&bits[h]));
        u+=best;
    }
    d[i]=short(known-u);
    a[i]=short(known);
}
"""
def series():
    # Subsets ordered by the eight omitted levels, lexicographic on the omissions.
    z=np.fromiter((((1<<29)-1)^sum(1<<j for j in sub) for sub in combinations(range(29),8)),count=comb(29,21),dtype='u4')
    assert np.bitwise_count(z).min()==21 and np.bitwise_count(z).max()==21
    assert len(np.unique(z))==comb(29,21)
    return z
def blocks(x):
    # Keep maximal support masks only among axes competing for the same observation.
    n=np.arange(41)
    r=(x.astype('u4')<<np.arange(29,dtype='u4')[:,None,None]).sum(1,dtype='u4').reshape(-1,41)
    covered=(r[:,:,None]|r[:,None,:])==r[:,None,:]
    better=(r[:,:,None]!=r[:,None,:])|(n[:,None]>n)
    keep=(~(covered&better).any(2))&(r!=0)
    retained=r[keep].copy()
    row=np.r_[0,keep.sum(1).cumsum()].astype('i4')
    alloc=x.sum(0).max(-1).sum(-1).astype('i4')
    return alloc,retained,row
def check_cases(x,keys,delta,alloc,indices):
    # FP64 count from scratch, with no mask reductions.
    ids=np.unique(np.r_[indices,delta.argmin(),delta.argmax(),0,len(keys)-1])
    q=((keys[ids,None]>>np.arange(29))&1).astype('d')
    N=(q@x.transpose(1,0,2,3).reshape(29,-1).astype('d')).reshape(-1,21,6,41).max(3).sum((1,2))
    M=np.zeros(len(q))
    for i in range(29):
        M+=q[:,i]*sum(float(x[:,i,j].sum(0).max()) for j in range(6))
    assert np.array_equal(M,alloc[ids]) and np.array_equal(M-N,delta[ids])
    return len(ids)
def omitted(key):
    return ' '.join(str(j*5-70) for j in range(29) if not key>>j&1)
def run():
    start=perf_counter()
    Z.mkdir(exist_ok=True,parents=True)
    B,df,main=panel()
    keys=series();pre=perf_counter()
    n=len(keys);selector=cp.asarray(keys)
    fun=cp.RawKernel(CUDA,'equal',options=('--std=c++17',));fun.compile()
    out=cp.empty(n,'i2');aa=cp.empty_like(out)
    sync();setup=perf_counter()
    rng=np.random.default_rng(419867)
    rows=[];hists=[];nn=0;times=Counter();loops=0
    with Meter(.17) as meter:
        for j in [main]+[i for i in range(len(B)) if i!=main]:
            a=B[j];meter.active=str(j)
            t=perf_counter()
            av,bs,r=blocks(a);times['prepare']+=perf_counter()-t
            assert av.sum()==df.known_allocation[j]
            assert n<2**31 and len(bs)<2**31 and int(av.max())<=21*6
            t=perf_counter()
            g=[cp.asarray(u) for u in (av,bs,r)]
            sync();times['h2d']+=perf_counter()-t
            t=perf_counter()
            fun(((n+255)//256,),(256,),(selector,np.int32(n),*g,np.int32(126),out,aa))
            sync();times['kernel']+=perf_counter()-t
            t=perf_counter();v=cp.asnumpy(out);u=cp.asnumpy(aa);sync()
            times['d2h']+=perf_counter()-t
            loops+=len(bs)*n
            t=perf_counter()
            nn+=check_cases(a,keys,v,u,rng.integers(0,n,64))
            assert u.sum(dtype='i8')==comb(28,20)*int(av.sum())
            times['cpu_control']+=perf_counter()-t
            t=perf_counter()
            b=np.bincount(v.astype('i4')+2646,minlength=5293)
            assert b.sum()==n and len(b)==5293
            lo=int(v.min());hi=int(v.max())
            p=int(v.argmin());q=int(v.argmax())
            hists.extend(dict(condition=j,delta=int(h)-2646,n=int(b[h])) for h in np.flatnonzero(b))
            rows.append(dict(condition=j,**df.iloc[j,:5].to_dict(),wins=int(b[2647:].sum()),ties=int(b[2646]),loss=int(b[:2646].sum()),
                      minimum=lo,maximum=hi,low_alloc=int(u[p]),high_alloc=int(u[q]),
                      omit_min=omitted(int(keys[p])),omit_max=omitted(int(keys[q])),
                      sum_alloc=int(u.sum()),sum_delta=int(v.sum()),support_masks=len(bs)))
            if j==main or j%30==29:
                print('sets',j,n,len(bs),lo,hi,rows[-1]['wins'],rows[-1]['loss'],round(perf_counter()-start,2),flush=True)
                put(Z/'running.json',dict(conditions=len(rows),seconds=perf_counter()-start,first=rows[0]))
            times['summarize']+=perf_counter()-t
    records=pd.DataFrame(rows)
    dump(Z/'all_sets.csv',sorted(rows,key=lambda x:x['condition']))
    dump(Z/'spectrum.csv',hists)
    if meter.records:dump(Z/'all_sets_device.csv',meter.records)
    summary=dict(sets=n,conditions=len(rows),decisions=n*len(rows),terms=loops,model=model(),device=meter.stats(),
       seed=419867,fp64_pairs=nn,fp64_max_error=0,seconds=perf_counter()-start,build_keys=pre-start,setup=setup-pre,
       timers=dict(times),masks=hashlib.sha256(keys.tobytes()).hexdigest(),input=sha(D/'panel.npz'),
       wins=int(records.wins.sum()),ties=int(records.ties.sum()),loss=int(records.loss.sum()),
       all_win=int((records.minimum>0).sum()),all_lose=int((records.maximum<0).sum()),
       both=int(((records.minimum<0)&(records.maximum>0)).sum()),no_loss=int((records.minimum>=0).sum()))
    assert summary['wins']+summary['ties']+summary['loss']==n*450
    put(Z/'all_sets.json',summary)
    print(rows[0]);print(summary)
if __name__=='__main__':
    from collections import Counter
    run()
