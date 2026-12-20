"""BX3. Episode bookkeeping and validation before assigning full panels."""
from handling import *
from world_score import safe
from itertools import product
from lineage import R0
HISTORY=sorted(set(MEAS+[13,20,48,95,127,199,224,247]))
TAKE=TRAJECTORY+['focal.'+k for k in ('girth','curve','neck','nflex','crown','tail','depth','caudal','coat','loft','sight','scent','hind','injury','dental')]
TAKE=list(dict.fromkeys(TAKE))
SEED=1700407027
def recipe(rom=1.,scope='full',name='base',**kwargs):
    h=dict(rom=rom,scope=scope,name=name,threat=.60,load_code=4,shape=1,mu=1.,strength=1.,tilt=0,alternative=0.,voluntary=0.,
        work=1.,risk=1.,development=.003,meat_share=.08,weight=1.,rival='evolving',herb=True,food='thin',account=1.,
        block=0,prior=0.,sd=5.,arm_sd=.018,end=140,regime='stable',drift=0.,early=0.,other=1.,rigid=False,
        initial=1.,mass=1.,step=0.,rich=1.,opportunity=1.,power=1.,mutation=1.,social=1.,start='plains')
    assert not (set(kwargs)-set(h))
    return h|kwargs
def setup(s,h,n,offset,policy):
    p=FOOD[h['food']]|INFO[h['regime']]|dict(account=h['account'],contact=0.,early=h['early'],mut=h['mutation'],
            neutral=h['drift'],social=h['social'],armcost=h['power'])
    if h['rich']!=1.:p['resource']=h['rich']*p.get('resource',1.)
    seed=SEED+h['block']*100000+offset
    active=h['scope']
    group=[spec(stage='all' if active=='full' else ('arms_only' if active=='arm' else 'root'),
        competitor=h['rival'],prey=h['herb'],controls=p,seed=seed+i,start=h['start']) for i in range(n)]
    s.allocate(group)
    a=s.host(s.recipe)
    for k in range(2):
        # Arm access is a policy for the focal lineage. Rival access is held common.
        alive=(k==0 or h['rival']=='evolving')
        limited=k==0 and active in ('allocation','frozen','strength')
        if k==0:
            a[:,0,0,0]=np.log(h['mass'])
            a[:,0,5,0]=np.log(h['rom'])
            a[:,0,3,0]=np.log(h['initial'])
        if active=='strength' and k==0:a[:,0,[4,5,6],3]=[.052,.03,.032]
        a[:,k,3,1:3]=np.log([pb.build_parcel(90,0).L,pb.build_parcel(h['end'],0).L])
        a[:,k,3,3]=h['arm_sd'] if alive and not limited and not h['rigid'] else 0.
        # The smaller competitor has the reference shoulder excursion and normalized length.
        v=0. if not alive or (active=='frozen' and k==0) else h['sd']
        a[:,k,26]=[h['step'] if k==0 else 0.,-70.,70.,v]
        a[:,k,27]=[h['prior'],-4.,4.,.16 if h['voluntary'] and alive and not limited else 0.]
    assert ((a[...,0]>=a[...,1])&(a[...,0]<=a[...,2])).all()
    z=np.array([h.get(k,1.) for k in CONTROL])
    assert z[-1]>=0. and int(z[6]) in range(3)
    s.settings[:]=s.xp.asarray(z)
    s.settings[:n,0]=h['other']
    s.settings[n:,0]=h['opportunity'] if policy=='enabled' else 0.
    s.recipe=s.xp.asarray(a)
    s.start()
    return seed
def reconcile(s,x,o):
    q=x['qc'];nt=len(q)
    assert o.shape==(nt,s.w,2,len(FIELDS_H))
    np.testing.assert_array_equal(o[...,-1],q[...,:2].sum(2))
    cad=x['snapshot'].sum(2)
    earned=cad[:,:,[FIELDS['focal.kg'],FIELDS['rival.kg']]]
    assert not cad[:,:,[FIELDS['focal.held'],FIELDS['rival.held']]].any()
    assert np.isfinite(o).all()
    assert o[...,:14].min()>=0.
    assert np.all(o[...,8]<=o[...,6]) and np.all(o[...,6]<=o[...,5])
    assert np.all(o[...,12]<=o[...,8]+1.e-12)
    assert np.all(o[...,3]<=o[...,0]+1.e-6)
    got=o[x['time'],:,:,0]-o[x['time'],:,:,13]
    err=max(np.max(abs(earned-got)/np.maximum(1.,earned)),
        np.max(abs(o[...,4]+o[...,9]+o[...,13]-o[...,3])/np.maximum(1.,o[...,3])))
    assert err<1.e-10,err
    return float(err)
def cohort(s,h,n,offset,policy):
    t=perf_counter()
    seed=setup(s,h,n,offset,policy)
    first=s.host(s.pool[::s.d,:40,:])
    z=s.run(HISTORY,keep=True,visit=(ep:=Endpoints(s)))
    tm=perf_counter()
    r,check=account_all(s,z)
    q=z['qc']
    o=s.host(s.receipts)
    err=reconcile(s,z,o)
    assert policy=='enabled' or not o[:,:,0,8].any()
    if h['threat']==0.:assert not o[...,1:14].any()
    if h['alternative']==1.:assert not o[...,5:14].any()
    if h['scope']=='frozen':assert np.max(abs(r['endpoint'][:,26]-r['initial'][:,26]))<1.e-10
    sums=o.sum(0)
    change=r['transmission'].sum(1)
    # Weighted cohort averages and last current opportunities, keeping zero after every extinction.
    stop=z['terminal'][:,:,0].sum(1)
    mean_last=np.sum(z['genes'][:,:,:s.cap,26:]*(
         np.arange(s.cap)<z['terminal'][:,:,0,None])[...,None],axis=(1,2))/np.maximum(stop[:,None],1)
    np.testing.assert_allclose(mean_last[stop>0],r['endpoint'][stop>0,26:],rtol=1.e-11,atol=1.e-12)
    grid=trim(s,z,[FIELDS[k] for k in TAKE])
    intervals=np.stack([o[a:b].sum(0) for a,b in zip(CUTS[:-1],CUTS[1:])],1)
    assert np.allclose(intervals.sum(1),sums,atol=1.e-7)
    tally=counts_active(o)
    out=grid|dict(derived=ep.out,claims=sums,start=r['initial'],end=r['endpoint'],decision=r['decision'],
        contributions=change,history=o[HISTORY].transpose(1,0,2,3).astype('f4'),epochs=intervals,first=tally,
        opening=first.mean(1),start_sd=first.std(1))
    meta=dict(n=n,name=h['name'],policy=policy,seed=seed,key=offset,steps=s.steps,turns=s.turns,capacity=s.cap,
       breeders=q[...,:4].sum((0,1,2)).tolist(),max_err=q[...,7:12].max((0,1,2)).tolist(),checks=check,
       harvest_error=err,gpu_s=tm-t,seconds=perf_counter()-t)
    return out,meta
def counts_active(o):
    j=o[:,:,:,8]>0
    return np.where(j.any(0),j.argmax(0),len(j)).astype('u2')
def check():
    BURDEN.mkdir(exist_ok=True,parents=True)
    t=perf_counter()
    cases=[recipe(x,**y) for x,y in [(1.,{}),(1.65,dict(step=50.)),(1.75,dict(step=30.,shape=0,load_code=-2,voluntary=1.,threat=-1.)),
                 (1.65,dict(shape=-1,load_code=-3)),(1.5,dict(scope='allocation',step=60.,alternative=.4,load_code=-1)),
                 (1.,dict(scope='frozen',herb=False,rival='absent',threat=0.))]]
    suites=[];actions=0
    for dev in [False,True]:
        traces=[]
        s=Handler(dev)
        for k,h in enumerate(cases):
            for policy in ('enabled','blocked'):
                seed=setup(s,h,4,77000,policy)
                x=s.run([0,1,2,4,11],12,keep=True)
                o=s.host(s.receipts[:12]);err=reconcile(s,x,o)
                if policy=='blocked':assert not o[:,:,0,8].any()
                actions+=int(o[:,:,0,8].sum())
                traces.append(x|dict(encounters=o))
                if dev:print(k,policy,x['terminal'][:,:,0].sum(),o[:,:,0,6].sum(),o[:,:,0,8].sum(),err)
        suites.append(traces)
    assert actions>0
    errs={}
    for a,b in zip(*suites):
        for k in a:
            x,y=a[k].astype(float),b[k].astype(float)
            errs[k]=max(errs.get(k,0.),float((abs(x-y)/np.maximum(1.,abs(x))).max()))
            np.testing.assert_allclose(x,y,rtol=1.e-10,atol=1.e-9)
    record=dict(cells=len(traces),worlds=len(traces)*4,steps=12,offset=77000,held_on_each=actions//2,
                diffs=errs,seconds=perf_counter()-t)
    print(record)
    put(BURDEN/'paired.json',record)
if __name__=='__main__':check()
