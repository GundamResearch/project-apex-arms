"""Re-score all proposals in double precision. Exact finite fronts and unbiased denominators."""
from search import *
from collections import defaultdict
import time
L=RES/'qualified';L.mkdir(exist_ok=True)
def take(z,r,id,random_seed,eli):
    """A mixture of 1,024 floor-oriented, 2,048 nondominated, 1,024 random feasible.
    Draw without replacement or overlap. Top up from the next pool if necessary."""
    rng=np.random.default_rng(random_seed)
    floor=r.min(0)
    robust=floor+.04*np.log(r).mean(0)
    first=np.argsort(-robust,kind='stable')[:1024]
    left=np.ones(len(id),bool);left[first]=False
    # Recover archived elites still on the exact finite front; seeded thinning prevents
    # any one specific direction from receiving an unlimited evaluation budget.
    nd=non_dom(z)
    mask=nd&left
    old=np.flatnonzero(mask&np.isin(id,eli))
    anchors=np.unique(np.r_[z.argmax(1),r.argmax(1),floor.argmax()])
    anchors=anchors[mask[anchors]]
    others=np.setdiff1d(old,anchors)
    second=np.r_[anchors,rng.choice(others,min(len(others),1024-len(anchors)),replace=False)]
    left[second]=False
    target=2048-len(second)
    front=np.flatnonzero(nd&left)
    fill=rng.choice(front,min(len(front),target),replace=False)
    second=np.r_[second,fill];left[fill]=False
    third=rng.choice(np.flatnonzero(left),4096-len(first)-len(second),replace=False)
    selected=np.r_[first,second,third];assert len(np.unique(selected))==4096
    method=np.repeat([0,1,2],[len(first),len(second),len(third)])
    return selected,method,nd
def main():
    start=time.perf_counter()
    fn=Native(32,'v16');ref=Native(16,'d')
    records=[];audit=[];popkeys=[];parts=[]
    outs=[];fronts=[];allsets=list(runs())
    with Meter('qualification',.09) as m:
        for ri,(code,fixed,guided,seed) in enumerate(allsets):
            m.stage=code
            run=STAGE/code
            meta=readj(run/'run.json')
            n=meta['batch']
            nall=n*meta['generations']
            t=time.perf_counter()
            xx=np.empty((N,nall),'f4');yy=np.empty((len(OUT),nall),'f8')
            amax=np.zeros(len(OUT));bmax=amax.copy()
            for j,row in enumerate(meta['rows']):
                p=run/f'g{j:02d}.npz'
                assert sha(p)==row['sha256']
                block=np.load(p);a=block['A'];y=block['Y']
                assert a.flags.c_contiguous
                assert (a>=LOW[:,None]-1e-6).all() and (a<=HIGH[:,None]+1e-6).all()
                assert np.all(a[25]==np.rint(a[25]))
                if fixed:assert np.all(a[0]==1.)
                if j and guided:
                    parents=block['parents']
                    assert np.all(parents[:,:7*n//8]>=0) and np.all(parents<j*n)
                else:assert np.max(block['parents'])==-1
                f64=ref(a.astype('f8'));simd=fn(a)
                assert np.isfinite(f64).all() and np.isfinite(simd).all()
                valid=f64[fx]>=1
                da=abs(simd-f64);db=abs(y-f64)
                e=np.maximum(abs(f64[:,valid]),1e-12)
                amax=np.maximum(amax,(da[:,valid]/e).max(1));bmax=np.maximum(bmax,(db[:,valid]/e).max(1))
                audit.append(dict(source=code,gen=j,n=n,n_f64=int(valid.sum()),n_cuda=int((y[fx]>=1).sum()),n_simd=int((simd[fx]>=1).sum()),
                    flip_cuda=int((valid!=(y[fx]>=1)).sum()),flip_simd=int((valid!=(simd[fx]>=1)).sum()),
                    max_cuda_relative_valid=float((db[:,valid]/e).max()),max_simd_relative_valid=float((da[:,valid]/e).max())))
                xx[:,j*n:(j+1)*n]=a
                yy[:,j*n:(j+1)*n]=f64
            keys=np.ascontiguousarray(xx[1:3].T).view('u8').reshape(-1)
            popkeys.append(keys)
            valid=np.flatnonzero(yy[fx]>=1.)
            y=yy[:,valid];z=obj(y);r=ratios(y)
            win=(r.min(0)>=1)&(r.max(0)>=1.05)
            selected,kind,nd=take(z,r,valid,seed+ri+810,block['EI'])
            # Store all exact non-dominated row indices and objective values. Full
            # proposals and raw FP32 calculations are recoverable by integer ID.
            front=valid[nd]
            np.savez(L/f'{code}_front.npz',ids=front,z=z[:,nd])
            fronts.append((ri,front,z[:,nd]))
            chosen=valid[selected]
            rec=dict(run=code,n=nall,n_valid=len(valid),n_front=len(front),n_strict=int(win.sum()),front_strict=int(win[nd].sum()),
                best_floor=float(r.min(0).max()),floor_id=int(valid[r.min(0).argmax()]),n_selected=len(chosen),selected_front=int(nd[selected].sum()),
                n_strict_selected=int(win[selected].sum()),sec=time.perf_counter()-t)
            records.append(rec)
            outs.append(dict(A=xx[:,chosen],Y=yy[:,chosen],source=np.repeat(code,len(chosen)),ids=chosen,kind=kind,front=nd[selected]))
            print(code,rec['n_valid'],rec['n_front'],rec['n_strict'],round(rec['best_floor'],5),round(rec['sec'],2),flush=True)
            table(RES/'qualification.csv',records)
            table(RES/'all_precision.csv',audit)
        m.stage='finite-union'
        # A collision in the first two nonconstant float32 fields can only OVER-count
        # duplicates. Re-read every collided row and compare all bytes.
        key=np.concatenate(popkeys)
        ix=np.argsort(key);dk=key[ix[1:]]==key[ix[:-1]]
        check=np.unique(np.r_[ix[:-1][dk],ix[1:][dk]])
        seen=set()
        for p in check:
            ri,j0=divmod(int(p),nall)
            gen,offset=divmod(j0,n)
            b=np.load(STAGE/allsets[ri][0]/f'g{gen:02d}.npz')['A'][:,offset]
            seen.add(b.tobytes())
        dup=int(len(check)-len(seen))
        spec=dict(n_proposed=len(key),n_duplicate=dup,n_unique=len(key)-dup,collided_keys_checked=len(check),
            valid=sum(r['n_valid'] for r in records),strict=sum(r['n_strict'] for r in records),
            max_simd_rel_valid=max(r['max_simd_relative_valid'] for r in audit),max_gpu_rel_valid=max(r['max_cuda_relative_valid'] for r in audit),
            flip_cuda=sum(r['flip_cuda'] for r in audit),flip_simd=sum(r['flip_simd'] for r in audit))
        target={k:np.concatenate([o[k] for o in outs],axis=-1) for k in outs[0]}
        global_masks=[]
        for arm in ['F','O']:
            gparts=[(i,n,z) for i,n,z in fronts if allsets[i][0].startswith(arm)]
            pts=np.concatenate([z for _,_,z in gparts],axis=1)
            idg=np.concatenate([i*nall+k for i,k,_ in gparts])
            mask=non_dom(pts)
            np.savez(L/f'{arm}_front.npz',global_ids=idg[mask],z=pts[:,mask])
            spec[arm+'_finite_front']=int(mask.sum())
            global_masks.append(idg[mask])
        target['global_id']=np.concatenate([i*nall+o['ids'] for i,o in enumerate(outs)])
        target['global_front']=np.isin(target['global_id'],np.concatenate(global_masks))
        save_npz(L/'pool.npz',**target)
        spec.update(n_stage2=target['A'].shape[1],elapsed_s=time.perf_counter()-start)
        writej(RES/'screen.json',spec)
        checkpoint('qualification',**spec)
        print('done',spec,flush=True)
    fn.close();ref.close()
if __name__=='__main__':main()