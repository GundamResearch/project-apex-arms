from experience import *
import sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import defaultdict
PATH=CP/'horizons'
MODES=['allocation','length','grip','power','calibration','joint','power_read','all']
def plans():
    for mode in MODES:
        for value in ['success','mass']:
            yield mode,60,0,1,value,96 if mode in ['allocation','length'] else 24
    for rom,norm,aspect in [(40,0,1),(50,0,1),(70,0,1),(72,0,1),(60,1,1),(60,0,0),(60,0,2)]:
        for mode in ['allocation','length','grip','power','calibration','joint']:
            yield mode,rom,norm,aspect,'success',24
def tag(p):return '_'.join(map(str,p))
def piece(p,k):
    mode,rom,norm,shape,value,h=p
    a={'allocation':11,'length':15}.get(mode,165)
    full=mode in ['all','power_read']
    if full:
        r=range(k,min(k+5,a))
    else:r=range(a)
    return dict(p=list(p),subset=list(r),batch=k)
def process(q):
    p=q['p'];key=tag(p)
    folder=PATH/key
    file=folder/(str(q['batch'])+'.json')
    if file.exists():
        x=get(file);assert x['input']==q
        return key,x['duration'],len(q['subset']),False
    start=perf_counter()
    rows,part,decisions=experiment(*p,extra=True,subset=q['subset'])
    v=[]
    for i,a in zip(q['subset'],part):
        z=a[23];v.append(dict(visible=i,**z,strict=sum(h['strict'] for h in decisions if h['visible']==i and h['count']==24)))
    primary=key.startswith('allocation_60_0_1_success') or key.startswith('length_60_0_1_success')
    first=decisions if primary else [q for q in decisions if q['count']==24 and q['strict']]
    duration=perf_counter()-start
    put(file,dict(input=q,history=rows,states=v,choices=first,duration=duration))
    return key,duration,len(q['subset']),True
def collect(plans):
    reports=[];records=[];choices0=[];panels=[]
    for p in plans:
        mode,rom,norm,shape,value,h=p
        key=tag(p)
        spec=dict(mode=mode,rom=rom,norm=norm,shape=shape,value=value)
        files=[get(PATH/key/(str(k)+'.json')) for k in (range(0,165,5) if mode in ['power_read','all'] else [0])]
        assert all(f['input']==piece(p,f['input']['batch']) for f in files)
        assert sorted(j for f in files for j in f['input']['subset'])==list(range({'allocation':11,'length':15}.get(mode,165)))
        for f in files:
            choices0.extend(dict(**spec,**r) for r in f['choices'])
            panels.extend(dict(**spec,**r) for r in f['states'])
        m=[]
        for j in range(h):
            v=[f['history'][j] for f in files]
            r=combine([dict(den=int(a['den']),partition=a['partition'],trials=a['trials'],**{k:int(a['sum_'+k]) for k in MEASURES}) for a in v])
            row=dict(**spec,**r)
            records.append(row);m.append(row)
        s=m[23]
        reports.append(dict(**spec,**{k:s[k] for k in MEASURES},n_visible=sum(len(f['states']) for f in files),partition=s['partition'],
                        ms=sum(f['duration'] for f in files)*1000,strict=sum(x['strict'] for f in files for x in f['states'])))
    dump(CP/'learning.csv',records)
    dump(CP/'visible.csv',panels)
    dump(CP/'first.csv',choices0)
    dump(CP/'estimates.csv',reports)
    return reports
def run():
    PATH.mkdir(exist_ok=True,parents=True)
    code={k:sha(ROOT/'src'/k) for k in ['experience.py','experience_panel.py']}
    key=CP/'study.json'
    spec=dict(tags=[tag(p) for p in plans()],source=code,binary=sha(CP/'availability.npz'))
    if key.exists():assert get(key)==spec
    else:put(key,spec)
    work=[piece(p,k) for p in plans() for k in (range(0,165,5) if p[0] in ['all','power_read'] else [0])]
    start=perf_counter()
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',5))) as pool:
        fs=[pool.submit(process,m) for m in work]
        for j,job in enumerate(as_completed(fs)):
            k,dt,n,fresh=job.result()
            if j<4 or j%4==3 or j+1==len(fs):print(j+1,len(fs),k,round(dt,2),n,fresh,round(perf_counter()-start,1),flush=True)
    reports=collect(plans())
    for q in reports[:16]:print(q['mode'],q['value'],q['partition'],[round(q[k],6) for k in MEASURES],q['strict'],flush=True)
    print('complete',len(reports),round(perf_counter()-start,3))
if __name__=='__main__':run()
