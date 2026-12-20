"""CPU and CUDA bit-exact replay with a disassembled AVX-512 positive control."""
from equal_masks import *
import ctypes as ct,sys,os
from collections import Counter
import native
from concurrent.futures import ThreadPoolExecutor
def library(v):
    from numpy._core._multiarray_umath import __cpu_features__ as hw
    assert hw['POPCNT']
    if v:assert native.has_simd() and hw['AVX512VPOPCNTDQ']
    dll=native.build(v,ROOT/'src/equal_replay.c')
    f=ct.CDLL(str(dll)).match
    f.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
    f.restype=ct.c_int
    use=dict(vector=v,hash=sha(dll))
    if os.name=='nt':
        import capstone as cs,pefile
        pe=pefile.PE(str(dll))
        r=next(i for i in pe.DIRECTORY_ENTRY_EXPORT.symbols if i.name==b'match')
        dis=cs.Cs(cs.CS_ARCH_X86,cs.CS_MODE_64)
        stock=[]
        for j in dis.disasm(pe.get_data(r.address,16384),r.address):
            stock.append((j.address,j.mnemonic,j.op_str))
            if j.mnemonic=='ret':break
        use.update(instructions=len(stock),vpopcnt=sum(b=='vpopcntd' and 'zmm' in c for a,b,c in stock),
                popcnt=sum(b=='popcnt' for a,b,c in stock))
        assert use['vpopcnt']>0 if v else use['popcnt']>0 and not use['vpopcnt']
        (Z/('vector.txt' if v else 'scalar.txt')).write_text('\n'.join(f'{a:x} {b} {c}' for a,b,c in stock),encoding='ascii')
        pe.close()
    print(use,flush=True)
    return f,use
def independent(x):
    # Build each row as a little-endian bit string over the 29 values.
    # Do not remove dominated axes. Exact duplicates and empty sets are immaterial.
    code=np.packbits(x.transpose(0,2,3,1),axis=-1,bitorder='little')
    a=np.ascontiguousarray(code).view('<u4').reshape(126,41)
    groups=[];ptr=[0]
    for row in a:
        s=sorted(set(row.tolist())-{0})
        if s:groups.extend(s);ptr.append(len(groups))
    val=np.array([sum(int(x[:,j,k,:].sum(axis=0).max()) for k in range(6)) for j in range(29)],'i4')
    return val,np.array(groups,'u4'),np.array(ptr,'i4')
def execute(n,keys,bundle,pool,f,threads=12):
    a,b,s=bundle
    assert all(v.flags.c_contiguous for v in (keys,a,b,s))
    out=np.empty(n,'i2');known=np.empty(n,'i2')
    bounds=np.linspace(0,n//64,threads+1,dtype=int)*64;bounds[-1]=n
    def region(p):
        l,r=bounds[p:p+2]
        return f(keys[l:].ctypes.data,r-l,a.ctypes.data,b.ctypes.data,s.ctypes.data,len(s)-1,out[l:].ctypes.data,known[l:].ctypes.data)
    if threads>1:points=sum(pool.map(region,range(threads)))
    else:points=region(0)
    return out,known,points
def serial(keys,pack,cpkeys,fun):
    z=len(keys)
    a=cp.empty(z,'i2');b=cp.empty_like(a)
    inputs=[cp.asarray(k) for k in pack]
    fun(((z+255)//256,),(256,),(cpkeys,np.int32(z),*inputs,np.int32(len(pack[-1])-1),a,b))
    return cp.asnumpy(a),cp.asnumpy(b)
def run():
    vs,info=library(True);ss,sinfo=library(False)
    B,df,j=panel()
    orig=get(Z/'all_sets.json')
    keys=series()
    assert hashlib.sha256(keys.tobytes()).hexdigest()==orig['masks']
    # Verify coverage by complement and sorted rank.
    assert np.all(np.bitwise_count(keys^((1<<29)-1))==8)
    threads=int(os.getenv('APEX_JOBS','12'))
    fun=cp.RawKernel(CUDA,'equal',options=('--std=c++17',));fun.compile()
    ck=cp.asarray(keys)
    sync()
    n=len(keys)
    t=perf_counter()
    speed=[];checks=[]
    with Meter(.2) as meter, ThreadPoolExecutor(max_workers=threads) as pool:
        f=blocks(B[j])
        for _ in range(3):
            for name in ('parallel','scalar','vector','cuda'):
                meter.active=name
                start=perf_counter()
                if name=='cuda':g,h=serial(keys,f,cp.asarray(keys),fun)
                else:
                    g,h,done=execute(n,keys,f,pool,ss if name=='scalar' else vs,threads if name=='parallel' else 1)
                    assert done==(0 if name=='scalar' else n//64*64)
                s=perf_counter()-start
                if not speed:truth=g,h
                assert np.array_equal(g,truth[0]) and np.array_equal(h,truth[1])
                speed.append(dict(repeat=_,name=name,seconds=s,n=n))
                print(name,round(s,5),flush=True)
        dump(Z/'timing.csv',speed)
        # Replay the full logical output with independently prepared masks.
        for i,x in enumerate(B):
            meter.active='replay'
            start=perf_counter();pack=independent(x);t0=perf_counter()
            g,h,done=execute(n,keys,pack,pool,vs,threads)
            t1=perf_counter()
            assert done==n//64*64
            b=blocks(x)
            t2=perf_counter();u,v=serial(keys,b,ck,fun);t3=perf_counter()
            assert np.array_equal(g,u) and np.array_equal(h,v)
            checks.append(dict(condition=i,terms=len(pack[1])*n,cuda_terms=len(b[1])*n,count=n,vectorized=done,vector=t1-t0,
                 cuda=t3-t2,prepare=t0-start,cuda_prepare=t2-t1,wins=int((u>0).sum()),ties=int((u==0).sum()),loss=int((u<0).sum()),
                 digest=hashlib.sha256(g.tobytes()+h.tobytes()).hexdigest()))
            if i%30==29:print('full',i+1,len(B),round(t3-t,2),flush=True)
    a=pd.DataFrame(checks)
    for k in ['wins','ties','loss']:assert int(a[k].sum())==orig[k]
    dump(Z/'replay.csv',checks)
    dump(Z/'replay_device.csv',meter.records)
    m=pd.DataFrame(speed).groupby('name').seconds.median()
    rpt=dict(seconds=perf_counter()-t,device=meter.stats(),instructions=[info,sinfo],threads=threads,summary=a.drop(columns=['digest','condition']).sum().to_dict(),
           median=m.to_dict(),speedup_vs_parallel=m.parallel/m.cuda,speedup_vs_scalar=m.scalar/m.cuda,max_error=0)
    print(rpt['summary'],m.to_dict(),flush=True)
    put(Z/'replay.json',rpt)
if __name__=='__main__':run()
