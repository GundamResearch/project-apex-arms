"""BQ2. Matched location and single-locus perturbations."""
from actor import *
TIMES=[0,3,15,79,175,263]
PREFIX=45181630019
BLOCKS=256
def regimes():
    rows=[]
    for z,label in enumerate(['stable','wind','flip']):
        for h,l in product([False,True],[0,1]):
            rows.append(dict(regime=label,prey=h,law=l,panel='primary',controls={},
                 rep=4096 if label=='stable' else 1024,seed=PREFIX+z*1000000))
    for name,test in [('fast',dict(preyV=1.30)),('slow',dict(preyV=.70)),('no_carrion',dict(scav=0.)),
                      ('sharp',dict(sight=1.4)),('blur',dict(sight=.6)),('half',dict(mindcost=.5)),
                      ('moderate',dict(meal=.17,resource=1.,fecund=1.,days=2.4,excess=1.))]:
        for l in [0,1]:
            rows.append(dict(regime='stable',prey=True,law=l,panel=name,controls=test,rep=1024,seed=PREFIX))
    return rows
def make_panel(h,n,start=0):
    policy=dict(account=1.,early=float(h['law']))|FOOD['thin']|INFO[h['regime']]|h['controls']
    return [spec(seed=h['seed']+start+j,controls=policy,prey=h['prey'],variant='noscan' if h['panel']=='no_carrion' else 'default') for j in range(n)]
def sample(s,h,n,start=0,verify=False):
    t=perf_counter()
    cases=make_panel(h,n,start)
    configured(s,cases)
    rows=conditions(h['panel']=='primary')
    v=Readout(s,TIMES,rows,verify=verify)
    result=s.run(TIMES,keep=True,visit=v)
    total=perf_counter()-t
    small,log=v.unpack(s)
    y=result['qc']
    out=trim(s,result,[FIELDS[k] for k in TRAJECTORY],())|small
    name=dict(n=n,steps=s.steps,first=cases[0].seed,last=cases[-1].seed,max_err=y[...,7:12].max((0,1,2)).tolist(),
        breeders=y[...,:4].sum((0,1,2)).tolist(),gpu_s=total,elapsed=perf_counter()-t,
        settings=len(rows),seat_events=int(small['values'][:,:,:,0].sum()))
    return out,log|name
def plan():
    return dict(columns=LABELS,definitions=PROBES,primary=conditions(),other=conditions(False),
        masks=['observed','reset mass','reset others','reset both'],times=TIMES,capacity=64,steps=264,turns=24,
        cells=regimes(),chunk=BLOCKS,history=TRAJECTORY,markers=ALL,fate=FATES,bounds=EDGES,regions=KEYS)
def traverse():
    for i,row in enumerate(regimes()):
        for start in range(0,row['rep'],BLOCKS):
            yield i,row,start,min(BLOCKS,row['rep']-start),ACT/f'panel_{i:02d}_{start:04d}.npz'
def run():
    ACT.mkdir(parents=True,exist_ok=True)
    path=ACT/'plan.json'
    book=plan()
    if path.is_file():assert get(path)==json.loads(json.dumps(book))
    else:put(path,book)
    sig=sha(path)
    now=perf_counter()
    entries=list(traverse())
    with Meter(.8) as m,ThreadPoolExecutor(2) as pool:
        queue=[]
        s=Seats()
        for z,(j,h,start,n,f) in enumerate(entries):
            file=f.with_suffix('.json')
            if file.exists() and f.exists():
                y=get(file)
                assert y['sha']==sha(f) and y['design']==sig and y['cell']==j and y['offset']==start
                continue
            m.active=f.stem
            y,meta=sample(s,h,n,start)
            meta.update(design=sig,cell=j,offset=start)
            if len(queue)>=2:queue.pop(0).result()
            queue.append(pool.submit(checkpointer,f,meta,y))
            if z%3==0 or z==len(entries)-1:
                print(z+1,len(entries),h['panel'],h['regime'],h['prey'],h['law'],round(meta['elapsed'],2),round(perf_counter()-now,1),flush=True)
                if m.records:dump(ACT/('gpu_'+m.stamp.replace(':','-')+'.csv'),m.records)
        for a in queue:a.result()
    put(ACT/('device_'+m.stamp.replace(':','-')+'.json'),dict(model=model(),stats=m.stats()))
if __name__=='__main__':run()
