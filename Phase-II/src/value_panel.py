"""CB1. Exact complete set of first-cohort interventions with hashed vote blocks."""
from value_map import *
from concurrent.futures import ThreadPoolExecutor
import os
BATCH=8
TAKE=1024
def where(code,off,j=None):
    return CB/code/(f'k{off:04d}_'+('start' if j is None else f'{j:05d}')+'.npz')
def book(code):
    block,n,param=CB_JOBS[code]
    return dict(label=code,block=block,n=n,width=N,batch=BATCH,masks=FULL+1,chunk=TAKE,
        overrides=param,parts=PARTS,fields=OBS,genes=AG,policies=LAYERS,limits=[-1,0,FULL],params=PARAM,
        regions=list(KEYS),version={k:sha(ROOT/'src'/k) for k in ['value_map.py','value_panel.py',
        'portable.py','windows_apex.py','behaviour.h','animal.h','arena.h','ledger.h','bounded.py']})
def available(f,signature):
    if not f.exists() or not f.with_suffix('.json').exists():return False
    m=get(f.with_suffix('.json'))
    assert signature==m['design'] and sha(f)==m['sha']
    return True
def entry(s,code,off,sig):
    f=where(code,off)
    if available(f,sig):
        with np.load(f) as v:data={k:v[k] for k in v if not k.startswith('control_')}
        return data
    t=perf_counter()
    d,m,z=prepare_key(s,code,off)
    data=compact_inputs(d)
    err=0.;gap=1.;rows=[];a=Stage(data,1)
    for mask,policy in product([-1,0,FULL],LAYERS):
        votes,records,exp0=ref_one(s,data,mask,policy)
        v,r,c=a.score([mask],policy,True,True)
        np.testing.assert_array_equal(v[0],votes)
        est,g=to_recruits(votes,data['route'])
        np.testing.assert_array_equal(est/131072.,exp0)
        err=max(err,abs(c[:,7:12]).max(),(abs(r[0]-records)/np.maximum(1.,abs(records))).max())
        gap=min(gap,g)
        rows.append((votes,records,exp0))
    assert err<1.e-9
    control=dict(control_votes=np.stack([q[0] for q in rows]),control_reports=np.stack([q[1] for q in rows]),
        control_expected=np.stack([q[2] for q in rows]),control_seats=z['seats'],control_census=z['census'])
    meta=m|dict(design=sig,off=off,seconds_with_audit=perf_counter()-t,err=err,gap=gap,
              included=int(d['valid'].sum()),occupied=int(data['initial'][:,:2].sum()))
    checkpointer(f,meta,data|control)
    return data
def run(code):
    b=book(code);p=CB/code/'design.json';p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert get(p)==b
    else:put(p,b)
    s=Expression()
    t=perf_counter();fresh=0;signature=sha(p);task=None
    with Meter(.75) as meter,ThreadPoolExecutor(1) as service:
        for off in range(0,b['n']*2,N):
            meter.active='prior'
            data=entry(s,code,off,signature);a=None
            for low in range(0,FULL+1,TAKE):
                target=where(code,off,low)
                if available(target,signature):continue
                if a is None:a=Stage(data,BATCH)
                now=perf_counter()
                votes=cp.empty((len(LAYERS),TAKE,N),'u4')
                for ix,mode in enumerate(LAYERS):
                    meter.active=target.stem+'_'+mode
                    for j in range(0,TAKE,BATCH):
                        votes[ix,j:j+BATCH]=a.score(np.arange(low+j,low+j+BATCH,dtype='i4'),mode)
                z=votes.get()
                assert not z[:,:,~data['valid']].any()
                assert z.max()<=6*128*16384
                if low in (0,FULL+1-TAKE):
                    with np.load(where(code,off)) as u:
                        mask_id=3 if low==0 else 6
                        np.testing.assert_array_equal(z[:,0 if low==0 else -1],u['control_votes'][mask_id:mask_id+3])
                sec=perf_counter()-now
                meta=dict(off=off,start=low,design=signature,seconds=sec,n=N*TAKE*3,
                    agents=3*TAKE*int(data['initial'][:,:2].sum()),decisions=24*3*TAKE*int(data['initial'][:,:2].sum()))
                if task:task.result()
                task=service.submit(checkpointer,target,meta,dict(votes=z));fresh+=1
                if meter.records:dump(p.parent/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
                print(code,off,low,meta['n'],round(sec,2),round(perf_counter()-t,2),flush=True)
            del a
        if task:task.result()
    if fresh:put(p.parent/('device_'+meter.stamp.replace(':','-')+'.json'),dict(fresh=fresh,elapsed=perf_counter()-t,model=model(),stats=meter.stats()))
if __name__=='__main__':
    for key in sys.argv[1:] or CB_JOBS:run(key)
