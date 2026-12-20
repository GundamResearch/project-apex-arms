"""Small independent verification of founder dispersal and control matching."""
import founder_panel as f
from founder_panel import *
def test():
    old=f.code;f.code=lambda g:old(g)+71
    arms={}
    n=12;offset=11136
    sim=Expression();cpu=Expression(device=False)
    r=[]
    for s in [sim,cpu]:
        q=[]
        for i in (0,3,6,9,10,14,22,31):
            a=list(design('allocation'))[i]
            t,start,d=place(s,a,offset,n)
            k=a['start_n']
            if k not in arms:arms[k]=d
            assert arms[k]==d
            assert (start['start'].sum(1)==k).all()
            assert ((start['start']>0).sum(1)==a['sites']).all()
            assert (start['start'].sum(0)[:6]==n*k/6).all()
            assert not start['start'][:,6:].any()
            z=s.run([0,1,9],10)
            q.append(z['qc'][:,:,:,:4])
        r.append(q)
    np.testing.assert_array_equal(*r)
    print('allocation passed',flush=True)
    with_public=donor_pool(sim,n,offset)
    hidden=donor_pool(sim,n,offset,True)
    full={}
    for a in design('donors'):
        if a['arm']!='whole':continue
        name=a['case'];k=a['start_n']
        src=hidden if name=='newcomer' else with_public
        _,y,d=place(sim,a,offset,n,src)
        if name=='adults':
            np.testing.assert_array_equal(sim.host(sim.pool),sim.host(src['states']))
            np.testing.assert_array_equal(sim.host(sim.pop),sim.host(src['census']))
        if name=='retained':
            full[k]=d
            np.testing.assert_array_equal(sim.host(sim.pool[::sim.d,:k]),sim.host(src['sampled'][:,:k]))
        if name=='replacement':assert full[k]==d
        if name in ('naive','both','newcomer'):
            np.testing.assert_array_equal(y['start'].sum(1),np.minimum(k,src['alive']) if name!='newcomer' else k)
        r=sim.run([0,19],20)
        assert np.isfinite(r['qc']).all()
    print('donors passed',flush=True)
    a=list(design('allocation'))[9]
    v,h=calculate(sim,a,offset,n,None)
    FSET.mkdir(parents=True,exist_ok=True)
    put(FSET/'controls.json',dict(identical=arms,meta=h,donor=with_public['meta'],no_focal=hidden['meta']))
    print(h)
if __name__=='__main__':test()
