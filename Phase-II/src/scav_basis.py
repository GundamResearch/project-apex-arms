"""CB5. Intervention in two distinct uses of one scavenging coordinate, with all other alleles paired."""
from value_parts import *
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import os
CASES=CB/'exchange'/'routes'
SKEY=7008023
REPEAT=4
ATT=[1.,0.,.5,1.5]
SUPPLY=[(.3,1.),(0.,1.),(.15,1.),(.6,1.),(1.,1.),(.3,.5),(.3,2.),(.3,0.)]
VARIANTS=[(1.,u) for u in ATT]+[(0.,1.),(2.,1.)]
BIT=1<<13
assert BIT*2==FULL+1 and PARTS['scavenging']==[25]
def plan():
    return dict(seed=SKEY,replicates=REPEAT,hosts=2048,batch=N,cases=[list(x) for x in VARIANTS],
        supply=[list(x) for x in SUPPLY],policy=LAYERS,paths=['old','request','attention','both'],
        source={f:sha(ROOT/'src'/f) for f in ['value_map.py','value_panel.py','behaviour.h','arena.h','ledger.h','scav_basis.py']},
        donor=sha(CB/'exchange'/'design.json'))
def draws(off,w=REPEAT):
    g=np.random.Generator(np.random.Philox([SKEY,off]))
    order=g.permuted(np.broadcast_to(np.arange(13),(w,N//2,13)),axis=2)
    masks=np.cumsum(1<<order,axis=-1)
    draw=np.r_[np.zeros((1,N//2),'i4'),masks[:,:,:-1].transpose(2,0,1).reshape(-1,N//2),
                np.full((1,N//2),BIT-1,'i4')].astype('i4')
    assert draw.shape==(2+12*w,N//2)
    return draw
@lru_cache(maxsize=8)
def source(off):
    f=where('exchange',off)
    assert available(f,sha(f.parent/'design.json'))
    with np.load(f) as data:
        v={k:data[k] for k in data if not k.startswith('control_')}
    return v
def all_requests(data,index):
    bits=np.repeat(index,2).astype('i4')
    use=((bits[:,None,None]&GENE_BITS)!=0)
    old=np.where(use,data['external'],data['naive'])
    assert np.array_equal(old[:,:,25],data['naive'][:,:,25])
    new=old.copy();new[:,:,25]=data['external'][:,:,25]
    return old,new
def counters(a,data,q,policy,account,att,validate=False):
    v,r,h=a.score([0,BIT],policy,True,True)
    # Codes for zeroed ghosts in r have already been removed in Stage.score.
    assert abs(h[:,7:12]).max()<1.e-9
    bill=a.bill.ravel()[:a.z*16].reshape(2,N,16).copy()
    assert np.isfinite(bill).all()
    A=data['params'][:N]
    val=lambda k:A[:,PARAM.index(k),None]
    assert (val('scav')==1.).all() and (val('excess')==.3).all() and (val('sink')==1.).all()
    assert (r[...,35]>=0.).all() and (r[...,35]<=1.).all()
    rfood=r[...,36];log=r[...,35]
    dm=np.where(data['valid'][:,None],r[...,29],1.)
    mass=np.where(data['valid'][:,None],r[...,34],M0)
    # Each row is an attention setting. Each column is an independently chosen bid setting.
    if account==0.:bid=dm/MEAT
    else:bid=val('bid')*24*val('days')*np.power(mass/M0,val('bid_exp'))
    want=bid*log
    competitors=bill[...,7]-want.sum(-1)
    assert competitors.min()>=-1.e-7
    rivals=np.maximum(0.,competitors)
    rem=np.maximum(0.,bill[...,5]-bill[...,6])
    current=data['initial']
    hazard=val('hazard')*(r[...,8]+r[...,9])+r[...,32]+r[...,28]+val('maturation')*np.log(mass/M0)
    crowd=val('crowd')*.12*(current[:,0]+current[:,1])[:,None]/64.
    net=val('fecund')*4.25*np.exp(-hazard-crowd)
    supply=np.asarray(SUPPLY)
    # C = 8 supply assumptions, i = two attention settings, j = two requests.
    asked=bid[:,None]*log[None,:]
    compete=asked.sum(-1)+rivals[:,None]
    avail=np.minimum(1.,supply[:,0,None,None,None]*.52*rem[None,:,None]/
        np.maximum(1.e-8,compete[None]+supply[:,1,None,None,None]*(128*22.*24)))
    shared=avail[...,None]*asked
    adequacy=(rfood[None,:,None]+shared)*MEAT/dm[None,:,None]
    rate=net[None,:,None]*adequacy/(.85+adequacy)
    raw=np.floor(np.clip(rate,0.,128.)*16384.+.5).sum(-1).astype('u4')
    np.testing.assert_array_equal(raw[0,[0,1],[0,1]],v)
    assert not raw[...,~data['valid']].any()
    delta=float(abs(rate[0,[0,1],[0,1]]-r[...,31]).max())
    assert delta<1.e-12
    if validate:
        audit=0.
        for i,(excess,sink) in enumerate(SUPPLY):
            a.params[:a.z,PARAM.index('excess')]=excess
            a.params[:a.z,PARAM.index('sink')]=sink
            for flip in [0,1]:
                if flip:a.report[:,:6,35]=log[::-1].reshape(-1,6)
                else:a.report[:,:6,35]=log.reshape(-1,6)
                a.call('account',a.z,a.pool,a.pop,a.env[0],a.params,a.hits,a.victim,a.claim,a.report,a.forage,a.weight,a.bill,cooperative=128)
                a.call('prefix_life',4*a.z,a.weight,a.pop,a.cdf,a.fert)
                np.testing.assert_array_equal(a.fert[:,0].reshape(2,N),raw[i,[0,1],[flip,1-flip]])
                z=a.report[:,:6,31].reshape(2,N,6)
                audit=max(audit,float(abs(z[:,data['valid']]-rate[i,[0,1],[flip,1-flip]][:,data['valid']]).max()))
        a.params[:a.z,PARAM.index('excess')]=.3
        a.params[:a.z,PARAM.index('sink')]=1.
        assert audit<1.e-12
        delta=max(delta,audit)
    if att==0.:
        np.testing.assert_array_equal(raw[:,0],raw[:,1])
    np.testing.assert_array_equal(raw[1,:,0],raw[1,:,1])
    assert (bill[...,6]+bill[...,8]<=bill[...,5]+1.e-6).all()
    return raw,delta,float(abs(h[:,7:12]).max()),r[...,0].mean(-1),v
def stage(off,account,att):
    d=source(off);a=Stage(d,2,False)
    a.params[:,PARAM.index('account')]=account
    a.params[a.z:,PARAM.index('scav')]=att
    return a
def onemask(a,d,mask,account,att,validate=False):
    a.old,a.foreign=all_requests(d,mask)
    logs=[];diff=error=0.;seen=[];votes=[]
    for policy in LAYERS:
        u,err,h,m,b=counters(a,d,mask,policy,account,att,validate)
        logs.append(u)
        diff=max(diff,err);error=max(error,h);seen.append(m);votes.append(b)
    return np.stack(logs),diff,error,np.stack(seen),np.stack(votes)
def smoke():
    d=source(0);q=draws(0)
    with np.load(where('exchange',0)) as x:canonical=x['control_votes'][3:6]
    t=perf_counter();records=[]
    for account,att in VARIANTS:
        a=stage(0,account,att)
        for j in (0,6,len(q)-1):
            u,e,h,m,v=onemask(a,d,q[j],account,att,True)
            if account==1. and att==1. and j==0:np.testing.assert_array_equal(canonical,v[:,0])
            records.append(dict(account=account,attention=att,trial=j,rate=e,ledger=h))
        print(account,att,u.shape,round(perf_counter()-t,2),flush=True)
    put(CASES/'test.json',dict(checks=records,n=3*len(records)*len(SUPPLY)*4*N,elapsed=perf_counter()-t))
    print('OK',max(v['rate'] for v in records))
if __name__=='__main__':smoke()
