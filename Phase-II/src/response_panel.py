"""CU. Rate, mechanism and suppression experiments. Checkpoint every independent cohort."""
from task_response import *
SWITCHES={'unchanged':({},'HR'),'no_arms':({'contact':0.},'HR'),'no_updating':({'learning':0.},'HR'),
    'neither':({'learning':0.,'contact':0.},'HR'),'no_innovation':({'mut':0.,'spread':0.},'HR'),
    'rival_fixed':({},'HR0'),'resident_fixed':({},'H0R0')}
def design():
    for k,n in [(4,4096),(2,2048),(6,2048)]:
        for code in [0,7,9,8,1,2,4,6,3,5]:
            yield test_plan(k,code,62,n)
    for label,(ctrl,guild) in SWITCHES.items():
        for code in [0,7]:
            yield test_plan(4,code,63,2048,ctrl,guild,label,False)
def activate():
    start=perf_counter()
    tag=get(CU/'checks.json')
    assert len(tag['checks'])==63 and tag['signatures']==[hashlib.sha256(source_u(d).encode()).hexdigest() for d in [False,True]]
    # Use separate source variants, but keep only one live array pool.
    s=None
    with Meter(1.) as met:
        stamp=met.stamp.replace(':','-')
        for p in design():
            key=p['key'];f=CU/key;f.mkdir(exist_ok=True,parents=True)
            record=f/'plan.json'
            if record.exists():assert get(record)==p
            else:put(record,p)
            pin=sha(record);beginning=len(met.records);t=perf_counter()
            n=p['width'];trials=p['trials'];total=0;fresh=0
            assert trials%n==0
            for offset in range(0,trials,n):
                file=slot(f,offset,-1)
                q=restore(file,pin,offset,-1)
                if not q:
                    if s is None or p['trace']!=s.trace:
                        if s is not None:
                            del s
                            cp.get_default_memory_pool().free_all_blocks()
                        s=Response(True,p['trace'])
                    met.active=key
                    d,u=trial(s,p,offset,n)
                    checkpointer(file,u|dict(design=pin,first=offset,cell=-1),d)
                    q=restore(file,pin,offset,-1);fresh+=1
                    print('CU',key,offset,u['last'],round(u['wall'],2),round(perf_counter()-start,1),flush=True)
                total+=q['last']
            if fresh and met.records[beginning:]:dump(f/('trace_'+stamp+'.csv'),met.records[beginning:])
            print('end',key,total,fresh,round(perf_counter()-t,2),flush=True)
    put(CU/('meter_'+stamp+'.json'),dict(records=met.stats(),seconds=perf_counter()-start,device=model()))
if __name__=='__main__':activate()
