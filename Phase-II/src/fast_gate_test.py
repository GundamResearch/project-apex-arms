"""Validate the full certificate and accelerated variants on the pilot histories."""
from sparse_sweep import *
import re
def test():
    ref=[line.split(' ',4) for line in (BP7/'direct.log').read_text().splitlines() if line.startswith('time ')]
    assert len(ref)==12
    z=Replay('broad',warp=1)
    rows=[]
    for name,ii,hh,ds,row in ref:
        i=int(ii);mode=int(hh);want=json.loads(row)
        t=perf_counter();h=first_setting(i,415+i,mode)
        initialize(z,h,64);z.store_events(120000,16)
        r=z.run([0,15,31,63],finish=64)
        v,e=z.export()
        dt=perf_counter()-t
        np.testing.assert_array_equal(v.sum((0,1,2,3)),want)
        assert np.array_equal(v[[0,15,31,63],...,0,6],r['snapshot'][...,FIELDS['focal.held']])
        q=np.array(z.runtime)
        if len(e):
            w=chord.trial(e[:,:10],mode-3,0.,DENSE)
            assert (w[:,0]==5.).all()
        rec=dict(id=i,mode=mode,prior_s=float(ds),sparse_s=dt,ratio=float(ds)/dt,checks=int(q[:,0].sum()),proposals=sum(want[:6]),replays=int(q[:,1].sum()),passes=want[5])
        print(rec,flush=True);rows.append(rec)
    dump(BP7/'pilot.csv',rows)
if __name__=='__main__':test()
