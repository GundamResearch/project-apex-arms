"""Generic checkpointing for CT and subsequent crossed panels. Adapted from the CQ2 runner."""
from exchange import *
from concurrent.futures import ThreadPoolExecutor
def experiments():
    for i,name in enumerate(MAIN):yield name,plan(name,i)
def restore(f,sig,off,index):
    if not f.exists() or not f.with_suffix('.json').exists():return False
    q=get(f.with_suffix('.json'))
    assert q['design']==sig and q['first']==off and q['cell']==index and q['sha']==sha(f)
    return q
def execute(entries,group,engine=Expression,startup=prior,transfer=insert,unit=None):
    s=None;t0=perf_counter()
    with Meter(1.) as log,ThreadPoolExecutor(1) as worker:
        stamp=log.stamp.replace(':','-')
        for name,design in entries:
            folder=CQ/group/name;folder.mkdir(exist_ok=True,parents=True)
            path=folder/'plan.json'
            if path.is_file():assert get(path)==design
            else:put(path,design)
            sig=sha(path)
            n=design['width'];rows=design['cells'];goal=2*design['attempts']//n
            tick=perf_counter();count=0;first_log=len(log.records);fresh=0;total=0
            task=None;origins=0
            for off in range(0,design['attempts']*2,n):
                prior_id=savepath(folder,off,-1)
                pre=restore(prior_id,sig,off,-1)
                if pre:total+=pre['kept']
                info=None
                for j,experiment in enumerate(rows):
                    f=savepath(folder,off,j)
                    if restore(f,sig,off,j):
                        assert pre;continue
                    if s is None:s=engine()
                    if info is None:
                        log.active=f'{name}_prep_{off}'
                        origins+=1
                        states,info,meta=startup(s,design,off,n)
                        if not pre:
                            total+=meta['kept']
                            checkpointer(prior_id,meta|dict(first=off,design=sig,cell=-1),info)
                        else:
                            with np.load(prior_id,allow_pickle=False) as a:
                                for k in a:np.testing.assert_array_equal(info[k],a[k])
                            for k in ('source_hash','kept','starts','residents'):assert meta[k]==pre[k]
                        print('prepare',group,name,off,n,meta['kept'],round(perf_counter()-tick,2),flush=True)
                    log.active=f'{name}_{off}_{j}'
                    out,m=transfer(s,design,off,n,experiment,info,states)
                    if task:task.result()
                    task=worker.submit(checkpointer,f,m|dict(design=sig,cell=j,exposure=experiment),out)
                    fresh+=1
                    if j==len(rows)-1 or fresh==1 or j%4==3:
                        print('insert',group,name,off//n*len(rows)+j+1,goal*len(rows),total,
                         round(m['wall'],2),round(perf_counter()-tick,2),round(perf_counter()-t0,2),flush=True)
                if task:task.result();task=None
                if info is not None:
                    del states,info
                    if log.records:dump(folder/('load_'+stamp+'.csv'),log.records[first_log:])
                count+=1
                if unit and count>=unit:return
            print('end',group,name,total,design['attempts'],fresh,round(perf_counter()-tick,2),flush=True)
            if fresh:
                put(folder/('device_'+stamp+'.json'),dict(start=stamp,fresh=fresh,sources=origins,elapsed=perf_counter()-tick,device=model()))
        stamp=log.stamp.replace(':','-')
    put(CQ/group/('wall_'+stamp+'.json'),log.stats())
