"""CM2x. Stream the entire original set of CPU ecosystems once through CUDA.
Store the comparison, hashes and all exceptions. The worlds are replicates of
existing experiments and are not additional independent histories.
"""
from live_repeat import *
from collections import Counter
CROSS=CM/'primary_gpu'
def assemble(plan,sig,j,off,n):
    width=plan['width'];assert n%width==off%width==0
    pieces=[];frames=[];hashes={}
    for a in range(off,off+n,width):
        x,m=record(plan,j,a,sig)
        pieces.append(x)
        hashes[str(a)]=m['sha']
        frames.append(m)
    out={}
    for k in pieces[0]:
        r=[z[k] for z in pieces]
        if k=='history':val=np.sum(r,0)
        elif k=='series_ch':val=np.mean(r,0)
        else:val=np.concatenate(r,0)
        out[k]=val
    return out,frames,hashes
def run_chunk(s,plan,sig,j,off,n,save=False):
    t=perf_counter()
    a,b,c=assemble(plan,sig,j,off,n)
    rt=perf_counter()-t
    h=plan['cells'][j]
    st=perf_counter()
    x,m=invoke_cm(s,h['h'],h['policy'],h['link'],n,off)
    s.sync()
    dt=perf_counter()-st
    hist={};anomaly=np.zeros(n,bool)
    for k in a:
        aa=a[k].astype('d');xx=x[k].astype('d')
        assert aa.shape==xx.shape
        err=abs(aa-xx)
        residual=err/np.maximum(1.,abs(aa))
        hist[k]=dict(terms=aa.size,absolute=float(err.max()),normalized=float(residual.max()),different=int(np.count_nonzero(err)))
        if k not in ('history','series_ch'):
            anomaly|=(residual>1e-8).reshape(n,-1).any(1)
    tests={}
    for key,slice0 in [('energy',[0,1,2,3,4,8,9,10,11,12,13,14]),('terminal',slice(None)),('claims',[1,6,8,17])]:
        err=(a[key][...,slice0]!=x[key][...,slice0]).reshape(n,-1).any(1)
        anomaly|=err
        tests[key]=int(sum(err))
    flips=int(sum(a['out_persistence']!=x['out_persistence']))
    loc=[int(v) for v in off+np.flatnonzero(anomaly)]
    detail=dict(plan=sig,cpu=c,checks=tests,exceptions=loc,residuals=hist,metadata=m)
    r=dict(j=j,off=off,n=n,paths=m['paths'],contacts=m['contacts'],uncertain=m['uncertain'],
      original_paths=sum(u['paths'] for u in b),original_contacts=sum(u['contacts'] for u in b),original_uncertain=sum(u['uncertain'] for u in b),
      seconds=dt,kernel=m['seconds'],read=rt,elapsed=perf_counter()-t,memory=cp.get_default_memory_pool().total_bytes(),
      terms=sum(u['terms'] for u in hist.values()),relative=max(u['normalized'] for u in hist.values()),
      exceptions=len(loc),census=tests['terminal'],flips=flips)
    if save:
        if loc or r['relative']>1e-8:
            np.savez_compressed(CROSS/f'alert_{j:02d}_{off:04d}.npz',**x)
        put(CROSS/f'replay_{j:02d}_{off:04d}.json',dict(report=r,**detail))
    return r
def main(n=512):
    plan=design_cm();_,sig=prepare(plan)
    CROSS.mkdir(parents=True,exist_ok=True)
    assert plan['n']%n==0
    s=Direct(True)
    rows=[];fresh=0
    name=sha(Path(__file__))
    src=CROSS/'spec.json'
    config=dict(n=n,cpu=sig,source=name,platform=model())
    if src.exists():
        frozen=get(src)
        for k in ('n','cpu','source'):assert frozen[k]==config[k]
    else:put(src,config)
    with Meter(1.) as log:
        for off in range(0,plan['n'],n):
            for j in range(len(plan['cells'])):
                log.active=f'{off}:{j}'
                f=CROSS/f'replay_{j:02d}_{off:04d}.json'
                if f.exists():
                    out=get(f)
                    assert out['plan']==sig
                    row=out['report']
                    assert (row['n'],row['j'],row['off'])==(n,j,off)
                else:
                    row=run_chunk(s,plan,sig,j,off,n,True)
                    fresh+=1
                rows.append(row)
                print('batch',len(rows),off,j,row['paths'],round(row['seconds'],2),row['relative'],row['exceptions'],
                       row['census'],row['flips'],round(perf_counter()-log.t,1),flush=True)
                if fresh and len(rows)%6==0:dump(CROSS/(log.stamp.replace(':','-')+'_partial.csv'),log.records)
    sums={k:sum(row[k] for row in rows) for k in ('n','paths','original_paths','contacts','original_contacts','uncertain',
             'original_uncertain','seconds','kernel','read','elapsed','terms','exceptions','census','flips')}
    sums.update(max_relative=max(row['relative'] for row in rows),gpu_bytes=max(row['memory'] for row in rows))
    assert sums['n']==36864
    dump(CROSS/'batches.csv',rows)
    put(CROSS/'verification.json',sums)
    if log.records and fresh:
        stem=log.stamp.replace(':','-')
        dump(CROSS/(stem+'_host.csv'),log.records)
        put(CROSS/(stem+'_host.json'),dict(fresh_batches=fresh,elapsed=log.duration,metrics=log.stats()))
    print(sums,flush=True)
if __name__=='__main__':main()