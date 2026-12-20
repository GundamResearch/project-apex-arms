"""CM5. Export the exact double coefficients of every disputed trajectory."""
from pursuit import *
from arcs_check import inspect,ctx,gzip
from concurrent.futures import ProcessPoolExecutor
import json,hashlib
from collections import Counter
HIST=OUT/'ecosystem/worlds/tracking'
TABLE=HIST/'arcs'
def all_inputs():
    for group,folder in [('baseline',HIST/'uncertainty/cases'),('interval',HIST/'interval/forks'),('recurrence',HIST/'recurrence/forks')]:
        for f in sorted(folder.glob('c*.json')):
            a=get(f);switch=len(set(x['alive'] for x in a['leaves']))>1
            for t in a['tree']:
                yield dict(group=group,world=f.stem,switched=int(switch),key=a['key'],cell=a['cell'],gen=t['gen'],
                     turn=t['turn'],unit=t['unit'],node=t['prefix'],verdict=t['answer'],args=t['arc'])
def replay(rec):
    x=rec['args'];v=np.array(x)
    raw,trace=pursuit(v[:32],v[32:],device=False,trace=True,simd=False)
    assert raw[0,0,0]==0 and raw[0,0,12]==1
    c=trace[0,0,:-1,11:15];assert np.all(np.isfinite(c)) and len(c)*x[22]==4.
    control=dict(initial=[float(z).hex() for z in [x[22],x[14],x[15],x[16],x[17],x[30],x[18],x[19],4.]],
                 steps=[[float(v).hex() for v in row] for row in c])
    ctx.prec=192
    y=inspect(control);assert y['hit']==rec['verdict'],(rec,y)
    if rec['switched']:
        ctx.prec=256
        t=inspect(control,48)
        assert t['hit']==y['hit']
    return {**rec,**y,'control':control}
def run():
    t=perf_counter();TABLE.mkdir(exist_ok=True,parents=True)
    items=list(all_inputs())
    assert Counter(x['group'] for x in items)==dict(baseline=get(HIST/'uncertainty/complete.json')['all_events'],interval=1652,recurrence=1940)
    compiled(False,False)
    values=[];tests=[]
    with ProcessPoolExecutor(max_workers=int(os.getenv('APEX_JOBS','10'))) as p:
        for i,r in enumerate(p.map(replay,items,chunksize=3)):
            z=r.pop('control')
            r['inputs_sha']=hashlib.sha256(json.dumps(z,sort_keys=True).encode()).hexdigest()
            r.pop('args')
            if r['switched']:tests.append(r|dict(control=z))
            values.append(r)
            if (i+1)%500==0 or i+1==len(items):print('verified',i+1,round(perf_counter()-t,2),flush=True)
    dump(TABLE/'audit.csv',values)
    (TABLE/'controls.json.gz').write_bytes(gzip.compress(json.dumps(tests).encode(),mtime=0))
    report=dict(nodes=len(items),unique=len(set(x['inputs_sha'] for x in values)),matched=sum(x['hit']==x['verdict'] for x in values),
                cases=len(tests),classes=dict(Counter(x['group'] for x in values)),hits=sum(x['hit'] for x in values),
                minimum_speed=min(x['minimum_signed_speed'] for x in values),
                maximum_depth=max(x['depth'] for x in values),checks=sum(x['visited'] for x in values),seconds=perf_counter()-t)
    put(TABLE/'review.json',report);print(report,flush=True)
if __name__=='__main__':run()
