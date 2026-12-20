"""CC1. Reconstruct all tickets for both guilds without using C allocation or the RNG implementation."""
from interference import *
from audit_food import Checks,tape
from moments import MEAT,M0
from motor_trial import compare
import sys
def check(q,s):
    n=s.host(s.pop).reshape(s.z,4).astype(int)
    mark=s.host(s.specimens)
    c=s.host(s.claim)
    legal=s.host(s.victim)
    obs=s.host(s.report)
    market=s.host(s.transfer[s.index]).reshape(s.z,2,-1)
    hit=s.host(s.hits)
    card=s.host(s.forages) if hasattr(s,'forages') else s.host(s.forage)
    mass=s.host(s.pool)[:,128:,0]
    energy=s.host(s.bill)
    votes=s.host(s.weight)
    ledger=s.host(s.encounters)
    param=s.host(s.params)
    keys=s.host(s.seeds)
    h=s.current
    for j,r in enumerate(n):
        w=j//s.d
        seed=int(keys[w,0])+2**32*int(keys[w,1])
        p=dict(zip(PARAM,param[w]))
        slots=np.r_[np.arange(r[0]),64+np.arange(r[1])]
        types=(slots>=64).astype(int)
        present=np.r_[np.arange(r[2]),128+np.arange(r[3])]
        a=legal[j][:,slots]
        hits=np.bincount(a[a>=0],minlength=256)
        q('kills / ticket list',hits,hit[j],0.)
        q('targets are alive',np.isin(a[a>=0],present),True,0.)
        d=p['herd'];weights=1000.*np.exp(mass[j,present])
        k=hits[present]
        L=-np.expm1(np.log1p(-1/d)*k)*.99*d
        factor=np.zeros(256)
        factor[present]=L/np.maximum(1,k)
        q('prey debit',card[j,present,3],weights*(d*.01+L))
        q('available energy',energy[j,5],.62*np.dot(weights,d*.01+L))
        if not len(slots):continue
        e=obs[j,slots]
        before=c[j][:,slots]
        signed=mark[j][:,slots]
        lost=np.maximum(0.,signed);held=np.maximum(-signed,0.)
        q('empty tickets',(before+abs(signed))[a<0],0.,0.)
        q('raw withholding',lost.sum(0),ledger[j,slots,13],1.e-10)
        q('raw retained',held.sum(0),ledger[j,slots,9],1.e-10)
        q('retained within earnings',np.minimum(before-held,0.),0.,1.e-9)
        target=np.zeros(256);target[present]=.62*weights
        q('claim ceiling',np.maximum(before+lost-target[a],0.),0.,1.e-9)
        tickets=(a>=0)*factor[a]
        paid=(before*tickets).sum(0)
        smaller=(before*tickets*(a<128)).sum(0)
        earned=paid.copy();portion=smaller.copy();columns=np.zeros((2,7))
        for kind in (0,1):
            use=types==kind
            enc=lost[:,use]*tickets[:,use]
            columns[kind,:3]=enc.sum(),(enc*(a[:,use]<128)).sum(),(held[:,use]*tickets[:,use]).sum()
            columns[kind,6]=r[kind]
            other=np.flatnonzero(~use)
            if not len(other):continue
            t=h['dividend']*columns[kind,0];m=h['dividend']*columns[kind,1]
            columns[kind,3]=t;columns[1-kind,4:6]=t,m
            if h['lottery']:
                val=tape(seed,j%s.d,s.index,0xfffffbb0+1-kind,3110)[2]
                idx=int(val)*len(other)//(2**32)
                paid[other[idx]]+=t;smaller[other[idx]]+=m
            else:
                paid[other]+=t/len(other);smaller[other]+=m/len(other)
        q('exchange',market[j],columns)
        q('credited intake incl incoming',e[:,36],paid)
        q('credited small intake',e[:,23],smaller)
        q('fresh intake flow balance',paid.sum(),earned.sum()+columns[:,3].sum())
        q('active claims',e[:,6],before.sum(0))
        q('visits',e[:,5],(a>=0).sum(0),0.)
        q('need',e[:,29],e[:,24]*p['days']*24+e[:,7])
        # Independent calculation of common residue without any protected or diverted mass counted twice.
        room=.62*np.dot(weights,d*.01+L)-paid.sum()
        bid=e[:,35]*p['scav']
        if p['account']>.5:bid*=p['bid']*24*p['days']*(e[:,34]/M0)**p['bid_exp']
        else:bid*=e[:,29]/MEAT
        avail=min(1.,max(0.,room)*p['excess']*.52/max(1.e-8,bid.sum()+128*22.*24*p['sink']))
        q('residue',energy[j,6:10],[paid.sum(),bid.sum(),avail*bid.sum(),room-avail*bid.sum()])
        q('scavenge',e[:,37],bid*avail)
        demand=(paid+bid*avail)*MEAT/e[:,29]
        cost=p['hazard']*(e[:,8]+e[:,9])+e[:,32]+e[:,28]+p['crowd']*.12*len(slots)/64
        fitness=p['fecund']*4.25*np.exp(-cost)*demand/(.85+demand)*(e[:,34]/M0)**(-p['maturation'])
        q('breeding rate',e[:,31],fitness)
        q('integer votes',votes[j,slots],np.rint(np.clip(fitness,0.,128.)*16384),0.)
def sweep(s,h,p,access,n,q=None):
    s.current=h;s.policy=p
    key=setup(s,h,n,82000,access)
    orig=s.host(s.pool).copy()
    def visit(a):
        if a.index in [0,3,17,98,131,207,263] and q is not None:check(q,a)
    y=s.run([0,1,3,15,31,132,263],keep=True,visit=visit)
    o=s.host(s.receipts);err=reconcile(s,y,o)
    if isinstance(s,Interference):
        v=check_market(s,y,o)
        assert err<1.e-10
    else:v=None
    for k,j in enumerate([0,64,128,256]):
        sl=slice(j,j+64*(1+(k>1)))
        y['genes'][:,:,sl][np.arange(sl.stop-j)>=y['terminal'][:,:,k,None]]=0.
    out=y|dict(receipts=o,pre=orig,transmission=s.host(s.history))
    if v is not None:out.update(market=v)
    return out
def trial():
    t=perf_counter()
    a=Interference(False);b=Interference(True);old=Motor(False)
    q=Checks();n=5
    record=[]
    tests=[(dict(dividend=0.),'whole','enabled'),(dict(),'whole','enabled'),
        (dict(lottery=True,account=2.),'silent','enabled'),(dict(dividend=.5,mode='isolated',force='open'),'disabled','blocked'),
        (dict(guild='H'),'whole','enabled'),(dict(guild='H'),'whole','blocked')]
    base={};num=0
    for j,(opts,p,access) in enumerate(tests):
        h=conditions_cc(block=201+j if j<5 else 205,**opts)
        age=perf_counter()
        x=sweep(a,h,p,access,n,q)
        y=sweep(b,h,p,access,n,q)
        err,units=compare(x,y)
        if j==0:
            v=sweep(old,h,p,access,n)
            for k in v:np.testing.assert_array_equal(v[k],x[k])
        if j==4:base=x
        if j==5:
            for k in x:np.testing.assert_array_equal(base[k],x[k])
        actual=x['market'][...,3].sum((0,1,2))
        if j in [1,2,3]:assert np.all(actual>0.)
        else:assert not actual.any()
        record.append(dict(settings=h,policy=p,access=access,n=n,age=264,seed=SEED+100000*h['block']+82000,
                max_relative=float(err),terms=units,given=actual.tolist(),census=int(x['terminal'][:,:,0].sum()),
                seconds=perf_counter()-age))
        print(j,actual,err,units,round(perf_counter()-t,2),flush=True)
    CC.mkdir(exist_ok=True,parents=True)
    data=dict(rows=record,independent=list(q.rows.values()),seconds=perf_counter()-t)
    dump(CC/'kernel.csv',list(q.rows.values()));put(CC/'smoke.json',data)
    print(sum(h['comparisons'] for h in q.rows.values()),max(h['max_scaled'] for h in q.rows.values()),flush=True)
if __name__=='__main__':trial()
