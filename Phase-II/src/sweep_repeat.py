"""BP8. Independent streams per setting, common across the three assistance rules."""
from sweep_panel import *
import os
FOLLOW=BP7/'repeat'
def repeat_plan():
    b=plan(False)
    assert b['cells'][21]['label']['arm']=='off'
    q=[dict(cell=i,label=b['cells'][j]['label']|dict(block=4100+i//3),source=j)
       for i,j in enumerate((21,24,25,35,38,39))]
    assert all(row['label']['case']=='broad' and row['label']['mode']==('off','medium','liberal')[i%3]
       and row['label']['id']==(1269,1825)[i//3] for i,row in enumerate(q))
    return b|dict(cells=q,interval=512,rep=4096,width=512)
def combine(f,parts,sig,rep,j):
    shards=[];meta=[];n=0
    for m in parts:
        q=get(m.with_suffix('.json'))
        assert q['cells']==[j] and q['offset']==n and sha(m)==q['sha'] and q['design']==sig
        assert q['end']==q['start']+q['n']-1
        if n:assert q['start']==meta[-1]['end']+1
        with np.load(m) as z:data={k:z[k] for k in z.files}
        data['events'][:,10]+=n*len(KEYS)
        if 'rechecks' in data:data['rechecks'][:,35]+=n*len(KEYS)*2*q['capacity']*q['turns']*2
        assert data['adult'].shape[0]==q['n']
        shards.append(data);meta.append(q);n+=q['n']
    assert n==rep
    out={k:np.concatenate([c[k] for c in shards]) for k in shards[0]}
    ev=out['events']
    if len(ev):
        assert (ev[:,10]<rep*len(KEYS)).all()
        out['events']=ev[np.lexsort((ev[:,13],ev[:,11],ev[:,10],ev[:,12]))]
    result={k:sum(u[k] for u in meta) for k in ('requests','replays','checks','qualified','recorded','gpu_s','all_s')}
    for name in ('call_count','rechecks'):
        if name in meta[0]:result[name]=sum(u[name] for u in meta)
    result.update(start=meta[0]['start'],end=meta[-1]['end'],cells=[j],design=sig,n=rep,rep=rep,
       max_err=np.max([v['max_err'] for v in meta],axis=0).tolist(),breeders=np.sum([v['breeders'] for v in meta],axis=0).tolist(),
       maximum=max(v['maximum'] for v in meta),check=max(v['check'] for v in meta),interval=meta[0]['interval'],
       steps=264,capacity=64,turns=24)
    assert result['recorded']==len(ev) and result['qualified']==out['certified'].sum()
    checkpointer(f,result,out)
def run_repeat(folder=FOLLOW,book=None,base='broad',prepare=None,collector=collect,creator=None):
    if book is None:book=repeat_plan()
    dest=Path(os.environ.get('APEX_WORK',folder))/'pieces'/folder.name
    dest.mkdir(exist_ok=True,parents=True);folder.mkdir(exist_ok=True,parents=True)
    path=folder/'plan.json'
    if path.exists():assert get(path)==json.loads(json.dumps(book))
    else:put(path,book)
    sig=sha(path);n=book['rep'];w=book['width']
    ts=perf_counter();s=None
    with Meter(.7) as log,ThreadPoolExecutor(1) as pool:
        job=None
        for j,it in enumerate(book['cells']):
            result=folder/f'p{j:04d}.npz';r=it['label']
            if result.exists() and result.with_suffix('.json').exists():
                m=get(result.with_suffix('.json'));assert m['design']==sig and m['sha']==sha(result)
                continue
            pieces=[]
            for offset in range(0,n,w):
                a=dest/f'b{j:03d}_{offset:04d}.npz'
                pieces.append(a)
                if a.exists() and a.with_suffix('.json').exists():
                    m=get(a.with_suffix('.json'));assert m['design']==sig and m['sha']==sha(a)
                    continue
                log.active=a.stem
                if s is None:s=Replay(base,warp=1) if creator is None else creator(base)
                if prepare is not None:prepare(s,r)
                frequency=book['interval'] if r['filter']>3 else 0
                out,meta=collector(s,r,min(w,n-offset),frequency,offset)
                meta.update(cells=[j],design=sig,offset=offset)
                if job:job.result()
                job=pool.submit(checkpointer,a,meta,out)
                print(a.stem,r['arm'],r['id'],round(meta['gpu_s'],2),meta['checks'],meta['qualified'],meta['recorded'],round(perf_counter()-ts,1),flush=True)
                if log.records:dump(folder/('device_'+log.stamp.replace(':','-')+'.csv'),log.records)
            if job:job.result()
            job=pool.submit(combine,result,pieces,sig,n,j)
        if job:job.result()
    put(folder/('run_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
if __name__=='__main__':run_repeat()
