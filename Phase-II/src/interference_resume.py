"""CC2. Continue unchanged production plan after a validation-only abort.
No model function, random coordinates, or design records change."""
import interference_panel as ip
import numpy as np
def zero_opportunity(s,h,n,off,policy,access):
    if h['threat']!=0.:return ip_orig(s,h,n,off,policy,access)
    assert h['name']=='no_arm_opportunity' and h['dividend']==1.
    s.policy=policy
    z,m=ip.run_one(s,h,n,off,access)
    v=s.host(s.transfer)
    # Require exact zeros in ALL six quantity fields in every patch and generation.
    assert np.isfinite(v).all() and not v[...,:6].any() and not z['claims'][:,:,1:14].any()
    a=v.sum(2)
    sums=a.sum(0)
    np.testing.assert_array_equal(sums[...,6],z['claims'][...,17])
    z.update(market=sums,marketpath=a[ip.HISTORY].transpose(1,0,2,3).astype('f4'))
    m.update(mind=policy,market_error=0.,amendment='CC2 zero opportunity')
    return z,m
ip_orig=ip.one_job
if __name__=='__main__':
    ip.one_job=zero_opportunity
    for group in ip.sys.argv[1:] or ('main','stress'):ip.run(group)
