"""BN paired ablations. Atomic panels per world type."""
from transmission import *
from time import perf_counter
REP=256
def design_file():
    return dict(rep=REP,ticks=display(),cells=[dict(cell=i,label=h) for i,h in enumerate(layout())],
         bounds=EDGES,fate=FATES,columns=ALL,regions=KEYS,derived=Endpoints.names,cuts=CUTS.tolist(),effects=TXNAMES)
def sample(s,h,n=REP,offset=0):
    t0=perf_counter()
    keys=build(s,h,n,offset)
    result=s.run(times=display(),keep=True,visit=(v:=Endpoints(s)))
    gpu=perf_counter()-t0
    path,check=summarize(s,result)
    q=result['qc']
    out=trim(s,result,[FIELDS[k] for k in TRAJECTORY],())|path|dict(derived=v.out)
    assert np.array_equal(result['terminal'][:,:,0].sum(1)>0,path['duration'].sum(1)==264)
    rec=dict(first_key=keys[0].seed,last_key=keys[-1].seed,rep=n,n=n,turns=s.turns,capacity=s.cap,steps=s.steps,
       max_err=q[...,7:12].max((0,1,2)).tolist(),breeders=q[...,:4].sum((0,1,2)).tolist(),
       path_check=check,elapsed=perf_counter()-t0,gpu_s=gpu,live=int(np.sum(result['terminal'][:,:,0].sum(1)>0)))
    return out,rec
def run():
    BN.mkdir(exist_ok=True,parents=True)
    f=BN/'plan.json'
    book=design_file()|dict(history=TRAJECTORY)
    if f.exists():assert get(f)==json.loads(json.dumps(book))
    else:put(f,book)
    sig=sha(f);h=layout()
    with Meter(.75) as log,ThreadPoolExecutor(1) as workers:
        t=perf_counter();s=Tracer()
        job=None
        for i,c in enumerate(h):
            a=BN/f'p{i:04d}.npz';b=a.with_suffix('.json')
            if a.is_file() and b.is_file():
                m=get(b)
                assert m['sha']==sha(a) and m['design']==sig;continue
            log.active=a.stem
            data,hdr=sample(s,c)
            hdr.update(cells=[i],design=sig)
            if job:job.result()
            job=workers.submit(checkpointer,a,hdr,data)
            if i%4==0 or i+1==len(h):
                print(i+1,len(h),c['food'],c['regime'],c['policy'],hdr['live'],round(hdr['gpu_s'],2),round(perf_counter()-t,1),flush=True)
                if log.records:dump(BN/('meter_'+log.stamp.replace(':','-')+'.csv'),log.records)
        if job:job.result()
    put(BN/('gpu_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
if __name__=='__main__':run()
