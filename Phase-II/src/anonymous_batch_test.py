"""Validate that batching only changes when raw data cross the host boundary."""
from anonymous_panel import *
def test_batch():
    n=6;off=90251;t=9
    donor,audit=collect(Escape(True),n,off,'active','borrowed',(t,),block=262,strict=False)
    s=Receivers(True);set_founders(s,n,off)
    pop=donor[t]
    g=make_panel(pop,off,t)
    records=[]
    for rec in ('native','new'):
        load_predators(s,pop if rec=='native' else None)
        for e in arms(0):
            args=(s,n,off,t,g,0,rec,e,3,263 if rec=='native' else 261)
            t0=perf_counter()
            x=single_many(*args)
            t1=perf_counter()
            y=test_many(*args)
            t2=perf_counter()
            err=0.;terms=0
            for q,r in zip(x[:2],y[:2]):
                if q is None:assert r is None;continue
                np.testing.assert_array_equal(q,r,err_msg=e)
                err=max(err,abs(q-r).max());terms+=q.size
            records.append(dict(recipient=rec,branch=e,terms=terms,max_abs=err,entry=t1-t0,batch=t2-t1))
    dump(CJ/'batch_test.csv',records)
    print(sum(a['terms'] for a in records),sum(a['entry'] for a in records),sum(a['batch'] for a in records),flush=True)
if __name__=='__main__':test_batch()
