"""BQ2 mechanical, arithmetic, feedback and non-interference checks."""
from actor import *
from bounded import Mutation
import math
def admit(x):
    # analytic count of midpoints strictly below a normalized threshold
    scale=1<<23
    return max(0,min(scale,math.ceil(x*scale-.5)))/scale
def share(start,b,tot):
    z=1<<32
    return (((start+b)*z+tot-1)//tot-(start*z+tot-1)//tot)/z if tot else 0.
def audit(s):
    pop=s.host(s.pop);f=s.host(s.fert).reshape(s.w,s.d,4)[:,:,0].astype('d')
    road=s.host(s.road[s.index//s.clock]);weight=s.host(s.weight).reshape(s.w,s.d,6*s.cap)
    az=[]
    for i in range(s.w):
        estimate=np.zeros(s.d)
        total=0.
        for k in range(s.d):
            amounts=f[i]*road[i,:,k]
            g=amounts.cumsum();a=g[-1]
            z=s.cap*admit(-math.expm1(-a/(s.cap*16384.)))
            total+=z
            if a:
                cut=[admit(y/a) for y in g]
                estimate+=z*np.diff([0.]+cut)
        answers={}
        for d in range(s.d):
            w=0
            for j in range(int(pop[i,d,0])):
                b=int(weight[i,d,j])
                q=share(w,b,int(f[i,d]))
                answers[d*s.cap+j]=(q*estimate[d],q,estimate[d])
                w+=b
            assert w==int(f[i,d])
        assert abs(sum(v[0] for v in answers.values())-total)<1.e-10
        az.append(answers)
    out=s.xp.empty((s.w,64))
    peak=np.zeros(3)
    n=0
    for seat in sorted(set().union(*(set(k) for k in az))):
        s.slot[:]=s.xp.asarray([seat if seat in a else -1 for a in az],'i4')
        s.read(out)
        y=s.host(out)
        for j,a in enumerate(az):
            if seat in a:
                peak=np.maximum(peak,abs(y[j,1:4]-a[seat]))
                n+=1
            else:assert not y[j].any()
    assert peak.max()<1.e-11
    return dict(error=peak.tolist(),count=n)
def test():
    xs=[]
    out=[]
    rows=conditions()
    for device in (False,True):
        s=Seats(cap=32,device=device)
        cases=[spec(seed=3171575+j,controls=dict(account=1.,early=float(j%3))|FOOD['thin']|INFO['stable'],
              start='wide' if j<2 else ('empty' if j==5 else 'plains'),competitor='absent' if j==3 else 'evolving',prey=j>0) for j in range(6)]
        s.allocate(cases)
        times=[0,1,15];r=Readout(s,times,rows,True)
        result=s.run(times,16,True,visit=r)
        baseline=Mutation(cap=32,device=device)
        x=baseline.allocate(cases).run(times,16,True)
        for k in x:np.testing.assert_array_equal(result[k],x[k])
        y,b=r.unpack(s);d=y['values']
        assert not np.any(d[5])
        assert (d[:,0,:,COL['S']]==(np.r_[np.full(5,45),0.])[:,None]).all()
        assert ((d[:,0,0,COL['index']]%2)==1).any()
        labels={(t,l):i for i,(t,l,a) in enumerate(rows)}
        # With the same targets, patch resets to the fixed values cannot affect fixed prey.
        for (t,l),i in labels.items():
            if t:np.testing.assert_array_equal(d[0,:,i],d[0,:,labels[0,l]])
        for k in ['fit24','fit06','high','low','innate']:
            assert ((d[... ,labels[0,k],COL['region']]==d[...,0,COL['region']])).all()
        # There can be no memory when gain is zero. Charging it at .24 can only reduce
        # or leave the rate in the paid-off version, under an otherwise identical controller.
        a,c=[d[:,:,labels[0,k]] for k in ['fit00','fit24_off']]
        for field in ['kill','pursue','indirect','partner_kill','partner_matched','shared','fresh','held']:
            np.testing.assert_allclose(a[...,COL[field]],c[...,COL[field]],atol=1.e-10,rtol=1.e-12)
        assert (a[...,COL['fitness']]>=c[...,COL['fitness']]).all()
        xs.append(d)
        s.feed()
        out.append(dict(device=device,share=audit(s),ledger=b,slots=d.shape))
    a,c=xs
    np.testing.assert_allclose(a,c,rtol=1.e-10,atol=1.e-10)
    rec=dict(trials=out,scaled=float(np.max(abs(a-c)/np.maximum(1.,abs(a)))),copies=float(np.max(abs(a[...,1]-c[...,1]))))
    print(rec)
    ACT.mkdir(parents=True,exist_ok=True)
    put(ACT/'checked.json',rec)
if __name__=='__main__':test()
