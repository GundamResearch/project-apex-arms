"""CM4x and CM3x full replays. Check input keys and CPU file hashes even on resume."""
import live_all as L
from live_all import *
from interval_panel import resource_plan
from recurrence_panel import plan_repeat
def replay(plan,n):
    _,sig=prepare(plan);name=plan['group']
    folder=L.CROSS=CM/(name+'_gpu')
    folder.mkdir(exist_ok=True,parents=True)
    config=dict(batch=n,plan=sig,input=sha(Path(L.__file__)),runner=sha(Path(__file__)),machine=model())
    source=folder/'spec.json'
    if source.exists():
        old=get(source)
        assert all(config[k]==old[k] for k in ('batch','plan','input','runner'))
    else:put(source,config)
    assert plan['n']%n==0
    rows=[];fresh=0
    s=Direct(True)
    with Meter(2.) as log:
        stem=log.stamp.replace(':','-')
        for off in range(0,plan['n'],n):
            for j in range(len(plan['cells'])):
                log.active=f'{name}_{off}:{j}'
                f=folder/f'replay_{j:02d}_{off:04d}.json'
                if f.exists():
                    v=get(f)
                    assert v['plan']==sig and v['cpu']==assemble(plan,sig,j,off,n)[2]
                    r=v['report']
                    assert (r['j'],r['off'],r['n'])==(j,off,n)
                else:
                    r=run_chunk(s,plan,sig,j,off,n,True)
                    fresh+=1
                rows.append(r)
                print(name,len(rows),off,j,r['paths'],round(r['seconds'],2),r['relative'],r['exceptions'],
                       r['census'],r['flips'],round(perf_counter()-log.t,1),flush=True)
                dump(folder/'batches.csv',rows)
                if log.records and fresh and len(rows)%3==0:dump(folder/(stem+'_host.csv'),log.records)
    z={k:sum(r[k] for r in rows) for k in ('n','paths','original_paths','contacts','original_contacts','uncertain',
             'original_uncertain','seconds','kernel','read','elapsed','terms','exceptions','census','flips')}
    z.update(max_relative=max(r['relative'] for r in rows),gpu_bytes=max(r['memory'] for r in rows))
    assert z['n']==plan['n']*len(plan['cells'])
    put(folder/'verification.json',z)
    if log.records and fresh:
        dump(folder/(stem+'_host.csv'),log.records)
        put(folder/(stem+'_host.json'),dict(fresh_batches=fresh,elapsed=log.duration,metrics=log.stats()))
    print(name,z,flush=True)
    del s
    cp.get_default_memory_pool().free_all_blocks()
if __name__=='__main__':
    replay(plan_repeat(),1024)
    replay(resource_plan(),384)
