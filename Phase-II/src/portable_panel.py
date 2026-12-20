"""BQ11. Checkpoints for fresh transfer tests. An interrupted batch is verified or repeated."""
from portable import *
def run(group):
    folder=PORT/group;folder.mkdir(exist_ok=True,parents=True)
    f=folder/'plan.json';book=design0(group)
    if f.exists():assert get(f)==book
    else:put(f,book)
    sig=sha(f);s=None;task=None;t0=perf_counter();fresh=0
    n=book['width'];cells=book['conditions'];goal=2*book['pairs']*len(cells)//n
    ts=0
    with Meter(1.) as log,ThreadPoolExecutor(1) as service:
        for off in range(0,2*book['pairs'],n):
            batch=None
            for j,a in enumerate(cells):
                target=file(group,off,j);m=target.with_suffix('.json')
                ts+=1
                if target.exists() and m.exists():
                    r=get(m);assert r['design']==sig and r['sha']==sha(target) and r['cell']==j and r['first']==off
                    continue
                if s is None:
                    s=Expression()
                    if group=='nocost':s.kernels=s.kernels|dict(encounter=free_social())
                if batch is None:
                    log.active='pre'
                    field,store,meta=prepare_sample(s,group,off,n)
                    batch=store
                    prior=file(group,off)
                    if prior.exists() and prior.with_suffix('.json').exists():
                        v=get(prior.with_suffix('.json'))
                        assert v['sha']==sha(prior) and v['design']==sig and all(v[k]==meta[k] for k in ('sites','initial','naive','key'))
                    else:checkpointer(prior,meta|dict(design=sig),store)
                log.active=target.stem
                out,h=transplant(s,group,a,off,n,field,store)
                if task:task.result()
                task=service.submit(checkpointer,target,h|dict(design=sig,cell=j),out)
                fresh+=1
                if fresh==1 or ts%4==0 or ts==goal:
                    print(group,ts,goal,off,j,a['mask'],round(h['seconds'],2),round(perf_counter()-t0,2),flush=True)
                    if log.records:dump(folder/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
            batch=None
        if task:task.result()
        if log.records:dump(folder/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
    if fresh:
        put(folder/('device_'+log.stamp.replace(':','-')+'.json'),dict(fresh=fresh,wall=perf_counter()-t0,model=model(),stats=log.stats()))
if __name__=='__main__':
    for label in SESSIONS:run(label)
