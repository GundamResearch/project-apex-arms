"""CF2. Pair five policies within a random tape. Retain only audited aggregates and scores."""
from axis_trial import *
from interference_score import extra
from itertools import product
import numpy as np
import os,json,sys
BASE_CF=CF/'masked'
KEEP_CF=['start','end','contributions','terminal','claims','market','first','start_sd','opening']
def compact(z):
    outcomes,metrics=extra(z)
    h=z['contributions']
    for j,k in enumerate(TXNAMES):outcomes['shaft_'+k]=h[:,26,j]
    outcomes.update(absolute_shift=np.abs(z['end'][:,26]),square_shift=z['end'][:,26]**2,
       absolute_angle=np.abs(z['end'][:,27]),arm=z['end'][:,3],arm_area=z['end'][:,4],
       grip=z['end'][:,6],head=z['end'][:,1],arc=z['end'][:,5],body=z['end'][:,0],
       selected_arm=h[:,3,1],selected_area=h[:,4,1],selected_head=h[:,1,1],
       final_census=z['terminal'][:,:,0].sum(1).astype('d'))
    assert all(np.isfinite(x).all() for x in outcomes.values())
    return {k:z[k] for k in KEEP_CF}|{'out_'+k:v for k,v in outcomes.items()}
def design_cf():
    arms=[]
    for j,(rom,model,code) in enumerate(product([1.75,1.5,1.],MODEL_CF,[4,-1])):
        states={k:axis_recipe(model,rom,code,j+230,k) for k in TRIALS}
        arms.append(dict(model=model,code=code,rom=rom,index=j,block=230+j,states=states,n=8192 if rom==1.75 else 4096))
    files=['axis_trial.py','axis_panel.py','interference_score.py','motor_score.py','handling_score.py',
       'interference.py','interference.h','motor_world.py','handling_trial.py','handling.py','burden.h','animal.h','behaviour.h',
       'ledger.h','arena.h']
    return dict(width=512,cells=arms,labels=TRIALS,transmission=TXNAMES,characters=GENE_NAMES,market=MARKET,
      regions=list(KEYS),counters=LOG_FIELDS,seed=SEED,steps=264,capacity=64,ticks=24,
      source={f:sha(ROOT/'src'/f) for f in files},inputs={n:sha(CA/n) for n in ['reference.csv.gz','arcs.csv','design.json']})
def expected_cf(record,h,z,n,off,m):
    assert record['key']==off and record['steps']==264 and record['n']==n
    validate_cc(h,z,record,off,n)
    assert record['policy']==('enabled' if m[-1]=='1' else 'blocked')
    assert record['seed']==SEED+100000*h['block']+off
    assert record['mind']=='whole'
    assert record['harvest_error']<1.e-9 and record['market_error']<1.e-7
    assert np.max(abs(z['end']-z['start']-z['contributions'][...,5]))<1.e-9
    assert np.max(abs(z['contributions'][...,:5].sum(2)-z['contributions'][...,5]))<1.e-9
    np.testing.assert_array_equal(z['out_persistence'],z['terminal'][:,:,0].sum(1)>0)
    np.testing.assert_array_equal(z['first'][:,0]<264,z['claims'][:,0,8]>0.)
    np.testing.assert_array_equal(z['out_selected_allocation'],z['contributions'][:,26,1])
def file_cf(j,k,m):
    return BASE_CF/f's{j:02d}_{m}_{k:04d}.npz'
def run_cf():
    BASE_CF.mkdir(exist_ok=True,parents=True)
    plan=design_cf()
    f=BASE_CF/'design.json'
    if f.exists():assert get(f)==json.loads(json.dumps(plan))
    else:put(f,plan)
    sig=sha(f);n=plan['width'];total=sum(c['n'] for c in plan['cells'])*len(TRIALS)
    done=new=0;s=None;task=None;t=perf_counter()
    with Meter(.9) as meter,ThreadPoolExecutor(1) as service:
        for off in range(0,max(c['n'] for c in plan['cells']),n):
            for item in plan['cells']:
                if off>=item['n']:continue
                j=item['index'];row={}
                for label,h in item['states'].items():
                    done+=n
                    target=file_cf(j,off,label)
                    side=target.with_suffix('.json')
                    if target.exists() and side.exists():
                        m=get(side)
                        assert m['design']==sig and m['state']==label and m['sha']==sha(target)
                        continue
                    if s is None:s=Direction()
                    meter.active=target.stem
                    z,m=invoke(s,h,label,n,off)
                    keep=compact(z)
                    m.update(state=label,cell=j,design=sig,regime=item['model'],desc='FP64 CUDA')
                    expected_cf(m,h,keep,n,off,label)
                    if task:task.result()
                    task=service.submit(checkpointer,target,m,keep)
                    del z
                    new+=n
                    if new==n or done%(5*n)==0 or done==total:
                        print('CF',done,total,off,j,label,round(m['seconds'],3),round(perf_counter()-t,1),flush=True)
                        if meter.records:dump(BASE_CF/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
        if task:task.result()
        if meter.records:dump(BASE_CF/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
    if new:put(BASE_CF/('timer_'+meter.stamp.replace(':','-')+'.json'),dict(model=model(),fresh=new,seconds=perf_counter()-t,stats=meter.stats()))
if __name__=='__main__':run_cf()
