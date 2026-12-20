"""BQ6. Cross-mode and frozen-ancestor checks including the 23-bit birth lottery."""
from reaction_panel import *
from scipy.special import expit,logit
def confirm():
    s=Plastic();r=Plastic(device=False)
    a=list(define('main'))
    pilot=[q|dict(block=q['block']+50) for q in a]
    reports=[];starts=[]
    for z in (s,r):
        w=configure(z,pilot,1)
        starts.append(z.host(z.pool))
        data=z.run([0,1,7,8,11],12,keep=True)
        reports.append((data,z.response(),z.births()))
    u,y,b=reports[0];t,v,c=reports[1]
    np.testing.assert_allclose(starts[0],starts[1],rtol=0.,atol=1.e-14)
    np.testing.assert_array_equal(u['qc'][...,:4],t['qc'][...,:4])
    np.testing.assert_allclose(u['genes'],t['genes'],atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(u['snapshot'],t['snapshot'],atol=1.e-8,rtol=1.e-10)
    np.testing.assert_array_equal(b[...,0],c[...,0])
    np.testing.assert_allclose(v,y,atol=1.e-10,rtol=1.e-10)
    # Independently challenge transformed values before any reproduction.
    w=configure(s,pilot,2)
    raw=s.host(s.pool).copy()
    s.express(1)
    q=s.host(s.bio).reshape(-1,len(FIELDS0))
    changed=s.host(s.pool)
    s.clear()
    np.testing.assert_array_equal(s.host(s.pool),raw)
    m=raw[:,:s.cap].reshape(-1,28)
    keep=q[:,11]>0.
    assert np.all((q[keep,2]>=-1.)&(q[keep,2]<=1.))
    expected=expit(logit(m[keep,19:21])+m[keep,26:]*q[keep,2,None])
    np.testing.assert_allclose(q[keep,3:5],expected,rtol=1.e-12,atol=1.e-12)
    np.testing.assert_array_equal(changed[:,64:],raw[:,64:])
    s.feed()
    fert=s.host(s.fert)[:,0].reshape(s.w,s.d)/16384
    roads=s.host(s.road[0]);u0=np.einsum('ij,ijk->ik',fert,roads)
    p0=-np.expm1(-u0/s.cap)
    independent=(np.ceil(8388608*p0-.5)/8388608*s.cap).sum(1)
    np.testing.assert_array_equal(independent,s.births()[:,0,2,0])
    old=Simulator()
    rule=pilot[0]
    scene=initial(rule,417,6)
    old.allocate(scene)
    o=old.run([0,1,6,31,40],41,keep=True)
    configure(s,[rule],6,417)
    main=s.run([0,1,6,31,40],41,keep=True)
    for f in ('snapshot','qc','terminal'):np.testing.assert_array_equal(o[f],main[f])
    np.testing.assert_array_equal(o['genes'],main['genes'][...,:26])
    # Mean-preserving rule and special pulses on additional histories.
    details=[]
    for k in ('mean_mind','mean_all','denovo','wave'):
        task=next(u for u in define('extra') if u['rule']==k and u['policy']=='density')
        out,meta=sample(s,[task|dict(block=92)],5,32)
        if k=='denovo':assert (out['initial'][:,26:]==0.).all()
        details.append(meta)
        print('pass',k,meta['checks'],flush=True)
    BQ6.mkdir(exist_ok=True,parents=True)
    info=dict(n=len(a),seed=w[0].seed,max_genes=float(abs(u['genes']-t['genes']).max()),
        snapshot=float(abs(u['snapshot']-t['snapshot']).max()),birth=float(abs(b-c).max()),
        expression=float(abs(expected-q[keep,3:5]).max()),tests=details)
    put(BQ6/'verification.json',info)
    print({k:v for k,v in info.items() if k!='tests'})
if __name__=='__main__':confirm()
