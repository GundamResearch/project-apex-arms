"""CM. Cross-check complete primary histories with the other processor."""
from live_sweep import *
from axis_trial import compare
def record(plan,id,off,sig):
    f=trace_path(plan,id,off);c=plan['cells'][id];m=get(f.with_suffix('.json'))
    assert m['sha']==sha(f) and m['design']==sig and m['cell']==id and m['key']==off
    assert m['policy_ch']==c['policy'] and m['link']==c['link']
    with np.load(f,allow_pickle=False) as raw:z={k:raw[k] for k in raw}
    validate_cm(c['h'],z,m,plan['width'],off)
    return z,m
def full(jobs=(5,15,0)):
    plan=design_cm();folder,sig=prepare(plan)
    s=Direct(True)
    rows=[]
    with Meter(.5) as M:
        for id in jobs:
            M.active=str(id)
            a,m=record(plan,id,0,sig)
            slot=plan['cells'][id]
            z,q=invoke_cm(s,slot['h'],slot['policy'],slot['link'],plan['width'],0)
            n,worst=compare(a,z,False)
            assert (a['energy'][...,0:5]==z['energy'][...,0:5]).all()
            np.testing.assert_array_equal(a['claims'][:,:,[1,6,8,17]],z['claims'][:,:,[1,6,8,17]])
            np.testing.assert_array_equal(a['terminal'],z['terminal'])
            np.testing.assert_array_equal(a['energy'][...,14],z['energy'][...,14])
            rows.append(dict(id=id,worlds=plan['width'],paths=m['paths'],contacts=m['contacts'],
              unclear=m['uncertain'],terms=n,error=worst,seconds=q['seconds'],maxima=q['max_err']))
            print('full',rows[-1],flush=True)
            put(CM/'replication.json',dict(implementation=model(),rows=rows,whole_host=M.stats()))
    if M.records:dump(CM/'replication_meter.csv',M.records)
if __name__=='__main__':full()