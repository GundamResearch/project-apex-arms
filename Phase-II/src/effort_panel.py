"""BV5C. Batch forward sweeps with reproducible survivors and extrema."""
from shaft_effort import *
def cells():
    for name in ['basis','shift']:
        for shape in ['wide','round','compact','long']:
            for b in settings():
                if b.gap:yield name,shape,b
def disk(name,shape,b):return EFFORT/'sweep'/(name+'_'+shape+'_'+b.key+'.npz')
def sweep():
    loc=EFFORT/'sweep';loc.mkdir(exist_ok=True,parents=True)
    info=dict(model=RULES,units=GOAL,rom=HINGES.tolist(),shapes=SIZES,phase=PHASE.tolist(),
       settings=[k.key for k in settings()],source={k:sha(ROOT/'src'/k) for k in ['shaft_effort.py','shaft_effort.h','shaft_geometry.py','pinch.h','tangent.h']})
    put(EFFORT/'design.json',info)
    sig=sha(EFFORT/'design.json')
    t=perf_counter();key='';events=[];count=0
    with Meter(.4) as log:
        tested=set()
        for j,(name,shape,b) in enumerate(cells()):
            loc=disk(name,shape,b);meta=loc.with_suffix('.json')
            if meta.exists() and loc.exists():
                q=get(meta);assert q['sha']==sha(loc) and q['plan']==sig
            else:
                log.active=loc.stem
                t0=perf_counter();cost=0
                if (name,b) not in tested:
                    tier_check(name,b)
                    tested.add((name,b))
                if (name,shape)!=key:
                    key=name,shape
                    ids=support(fields(name,1.,shape))
                    cost=ids.size*len(hand()[0])
                t1=perf_counter()
                inp=panel_inputs(name,b,shape,ids)
                t2=perf_counter()
                score0,raw=score(inp,True)
                t3=perf_counter()
                a=score0[...,1].astype(int);h=score0[...,2].astype(int)
                vid=np.where(a<0,-1,ids[a,h])
                assert np.all((score0[...,0]>0)==(vid>=0))
                assert np.all(np.diff(score0[...,0],axis=1)>=0)
                assert np.all(score0[0,...,0]>=score0[1,...,0])
                counts=score0[...,3]
                for k in [0,1]:assert (counts[:,:,0:1,k]==counts[:,:,:,k]).all()
                assert np.all(counts[:,:,:,2]<=counts[:,:,:,3])
                assert np.all(counts[:,1:,:,:]>=counts[:,:-1,:,:])
                np.savez_compressed(loc,results=score0,vertex=vid)
                q=dict(name=name,shape=shape,build=b.key,sha=sha(loc),plan=sig,
                    count=COUNT*len(PHASE),surfaces=int(cost),allowed=int(raw[1]),placed=int(raw[0]),
                    scenarios=len(RULES),efforts=raw[0]*len(RULES),prep=t1-t0,geometry=t2-t1,eval_s=t3-t2,total=perf_counter()-t0)
                put(meta,q)
                if log.records:dump(EFFORT/('monitor_'+log.stamp.replace(':','-')+'.csv'),log.records)
                count+=1
                del inp
            if j%4==0 or (j+1)%18==0:
                print(j+1,name,shape,b.key,q['placed'],round(q['total'],2),round(perf_counter()-t,2),flush=True)
            events.append(q)
    dump(EFFORT/'timing.csv',events)
    fields0={k:sum(x[k] for x in events) for k in ['count','surfaces','allowed','placed','efforts','prep','geometry','eval_s','total']}
    put(EFFORT/('observed_'+log.stamp.replace(':','-')+'.json'),dict(**fields0,fresh=count,summary=log.stats(),model=model()))
    print(fields0,flush=True)
if __name__=='__main__':sweep()