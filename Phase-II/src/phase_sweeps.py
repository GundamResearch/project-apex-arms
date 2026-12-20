"""CP2l. Offset the action menu or both dimensions of build space."""
from fine_movements import *
import fine_movements as fm
from pathlib import Path
M=FINE/'phase'
def centers(x):return tuple((a+b)*.5 for a,b in zip(x,x[1:]))
GRIDS={'turn':(S,D,centers(H)),'anatomy':(centers(S),centers(D),H)}
def profiles2(kind):
    s,d,_=GRIDS[kind]
    for i,(a,u) in enumerate(product(s,d)):yield i,a,u,build_parcel(a,u)
def motion2(kind,i):return M/kind/f'b{i:04d}.bin'
def spec2(kind):
    s,d,h=GRIDS[kind]
    return dict(name=kind,percent=list(s),delta=list(d),angles=list(h),az=320,prior=sha(FINE/'sweeps.json'),code=sha(Path(__file__)))
def execute(kind,limit=0):
    base=M/kind;base.mkdir(exist_ok=True,parents=True)
    assert get(FINE/'sweeps.json')==fm.define()
    sig=spec2(kind);f=base/'spec.json'
    if f.exists():assert get(f)==sig
    else:put(f,sig)
    token=sha(f);fresh=0;meta=[];start=perf_counter()
    with Meter(2.) as meter:
        for i,a,u,b in profiles2(kind):
            if limit and i>=limit:return
            meter.active=f'{kind}{i}'
            file=motion2(kind,i)
            if not file.exists():
                assert not any(arc.set_fixed(b,SAFE))
                record=[trial(i,h,b,320,inspect=(i%17==0 and h in GRIDS[kind][2][::9])) for h in sig['angles']]
                data=dict(index=i,percent=a,delta=u,design=token,actions=record)
                tmp=file.with_suffix('.tmp');tmp.write_bytes(zlib.compress(json.dumps(data).encode(),7));tmp.replace(file)
                fresh+=1
            data=read_file(file)
            assert [data['index'],data['percent'],data['delta'],data['design']]==[i,a,u,token]
            assert [q['axis'] for q in data['actions']]==sig['angles']
            meta.append(dict(index=i,percent=a,delta=u,cpu=sum(r['cpu'] for r in data['actions']),
                        cells=sum(r['count'] for r in data['actions']),sha=sha(file)))
            if i<3 or i%5==4:print(kind,i+1,fresh,len(sig['angles'])*(i+1),round(perf_counter()-start,2),flush=True)
        if meter.records:dump(base/('device_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
    dump(base/'arcs.csv',meta)
    put(base/'arcs.json',dict(builds=len(meta),count=len(meta)*len(sig['angles']),spec=token,
          cells=sum(r['cells'] for r in meta),cpu=sum(r['cpu'] for r in meta),wall=perf_counter()-start,device=meter.stats()))
if __name__=='__main__':
    for kind in GRIDS:execute(kind)
