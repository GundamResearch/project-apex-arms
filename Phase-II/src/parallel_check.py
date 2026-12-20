"""BP7. Gate timing uses records already evaluated by the full swept search."""
from sparse_sweep import *
from parallel_mouth import compare,changer,hullsubset,UP
import json
def stripped(warp):
    p=expand()
    # Compile the kernel without the rest of the pipeline when possible.
    if warp:p=changer(p,warp)
    return gpu(p,['gate_batch'])[0]
def compare_all():
    runs=[];data=compare()
    # The same items and order must be used by all implementations.
    a=np.vstack([np.column_stack((v,np.full(len(v),mode))) for v,mode,_ in data])
    expected=np.concatenate([k for x,m,k in data])
    print(len(a),a.shape,flush=True)
    xv=cp.asarray(np.c_[a,np.arange(len(a))],dtype='f8')
    result=cp.empty(len(a),'i4')
    metadata=[]
    for warp in (0,1,4,8,16,32):
        f=stripped(warp)
        sync()
        durations=[]
        result.fill(-1)
        for _ in range(2):
            e=cp.cuda.Event();g=cp.cuda.Event();e.record()
            f((((warp or 1)*len(xv)+127)//128,),(128,),(result,xv,np.int32(len(xv))))
            g.record();g.synchronize()
            durations.append(cp.cuda.get_elapsed_time(e,g))
        vals=result.get()
        cnt=int(sum(expected!=vals))
        metadata.append(dict(warp=warp,records=len(a),errors=cnt,first_ms=durations[0],second_ms=durations[1],
          registers=f.num_regs,local=f.local_size_bytes))
        print(metadata[-1],flush=True)
        if cnt:print(np.where(vals!=expected)[0][:10],flush=True)
    dump(BP7/'bench.csv',metadata)
    assert all(v['errors']==0 for v in metadata)
if __name__=='__main__':compare_all()
