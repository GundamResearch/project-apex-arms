"""CM1. Reconstruct actual initial decisions without the population simulator."""
from live_approach import *
from evasion_test import quad,uniform
from gallery_body import frame
from scipy.special import expit as logistic
def shots(s,changes,n=4):
    h=condition_cm(**changes)
    s.current=h
    s.select('active','attached')
    seed=setup(s,h,n,70431,'enabled')
    np.testing.assert_allclose(s.host(s.params[:,PARAM.index('disp')]),.04)
    s.call('encounter',s.z*2*s.cap,s.pool,s.pop,s.seeds,s.env[0],s.params,*s.geo,
            s.hits,s.victim,s.claim,s.report,0,logical=s.z)
    notes=s.host(s.encounters);pop=s.host(s.pop).reshape(-1,4)
    ix=np.where(np.arange(s.cap*2)[None,:]%s.cap<np.repeat(pop[:,:2],s.cap,axis=1))
    patch,slot=ix
    usable=notes[ix][:,:14]
    assert set(np.unique(usable[:,0])).issubset({0,1,2,3,4})
    actor=usable[:,0]>=2
    data=usable[actor]
    g=s.host(s.pool)[ix][actor]
    seed_short=seed+patch[actor]//s.d
    def words(j):
        return np.array([[uniform(a) for a in quad(int(k),int(y%s.d),0,int(i),j)] for k,y,i in zip(seed_short,patch[actor],slot[actor])])
    a,b,c,e=words(4000).T;u,v,f,y=words(4001).T
    prior=words(4002)[:,0]
    odds=words(100)[:,3]
    terrain=s.host(s.env[0]).reshape(s.z,-1)
    h1=terrain[patch[actor],25]
    h2=terrain[patch[actor],26]
    cfg=h['physical']
    angle=cfg['disp']
    if not cfg['guard']:
        flank=prior<logistic(1.74*g[:,23]+1.65*(h1-.50)+.68*h2)
        if cfg['mouth']!=2:flank[:]=bool(cfg['mouth'])
        cut=odds<logistic(.8*(b+v-1.))
        expected=np.where(flank,cut.astype(int),2)
        np.testing.assert_array_equal(data[:,2],expected)
    result,_,_,extra=frame(g,details=True)
    actual=g[:,:25].copy()
    actual[:,3]=np.log(result[:,19])
    mass,hip,cx,yaw=result[:,[0,2,4,7]].T
    original=cl.an.tensor(actual)
    tr=original['yaw']/yaw
    # cl.hunter uses the unmodified inertia and a lever ratio; correct to the
    # individual frame assembled independently above.
    bulk=(1.-.235*data[:,13])*(.64+.79*data[:,12])*(data[:,11]/1000.)**(-.132)
    velocity_factor=data[:,10]/bulk
    if h['fee']:
        anchor=np.array([quad(int(k),int(y%s.d),0,0xffffffc1+int(j),11)[0]>>31 for k,y,j in zip(seed_short,patch[actor],data[:,1])])
        velocity_factor=np.where(data[:,3]!=anchor,velocity_factor*(1.-h['fee']),velocity_factor)
    x=cl.design(g=actual,m=data[:,11],f=data[:,12],defense=data[:,13],gap=.2+4.8*a,
        offset=1.6*(b-.5),entry=.57+.43*c,evade=.12+.72*e,phi=20.+72.*u,heading=30.*(v-.5),
        lag=cfg['action'],law=cfg['smooth'],h=cfg['gait'],
        prey_params=dict(force=(.72+.56*f)*velocity_factor,speed=(.8+.4*y)*velocity_factor))
    # The gauge of height is independent of speed scaling in targets().
    x[:,14]+=original['cx']-cx
    x[:,5]*=tr
    assert np.allclose(x[:,0]**2,hip*cl.G,atol=1.e-11)
    raw=cl.pursuit(x,cl.actions([0.,-angle,angle]),device=False)
    order=np.array([2,4,0])[data[:,2].astype(int)]+1-data[:,3].astype(int)
    q=raw[np.arange(len(raw)),order]
    E=1.e-6*(mass*(4.*q[:,4]+q[:,5])+yaw*(4.*q[:,6]+q[:,7]))
    diff=abs(E-data[:,5])
    assert np.allclose(E,data[:,5],atol=1.e-8,rtol=1.e-9),(np.max(diff),np.argmax(diff),E[np.argmax(diff)])
    np.testing.assert_array_equal(q[:,0],data[:,6])
    np.testing.assert_array_equal(q[:,12],data[:,7])
    assert not data[:,8].any()
    out=dict(n=len(usable),launched=len(data),contacts=int(q[:,0].sum()),direct=int((data[:,2]==2).sum()),
        max_energy_MJ=float(diff.max()),mean_work=float(E.mean()),side_commands=int((data[:,2]<2).sum()),
        force_limit=float(q[:,8:11].max()),physical=cfg,preyV=float(velocity_factor.mean()))
    return out,usable

def c_checks():
    pairs=[];old=[];flip=[]
    tests=[{},dict(library=0,lag=.5,step=.25),dict(library=1,law=2,course=45.,fee=.2),
           dict(lag=1.,cue=1.,step=.0625,law=1,travel=1.),dict(z=1.,sigma=0.),dict(z=-1.,sigma=0.)]
    for dev in (False,True):
        e=Direct(dev,trace=True)
        a=[]
        for i,d in enumerate(tests):
            row,y=shots(e,d,8)
            if not dev:old.append(y)
            else:
                np.testing.assert_allclose(y,old[i],atol=1.e-8,rtol=1.e-9)
                row['fp64']=float(abs(y-old[i]).max())
            row.update(device=dev,i=i)
            pairs.append(row)
            print('CM1',dev,i,row['n'],row['launched'],row['max_energy_MJ'],flush=True)
            if i>=4:a.append(y)
        v,w=a
        pre=[1,2,9,10,11,12,13]
        np.testing.assert_array_equal(v[:,pre],w[:,pre])
        np.testing.assert_array_equal(v[:,0]>=2,w[:,0]>=2)
        active=v[:,0]>0
        assert np.all((v[:,3]+w[:,3])[active]==1.)
        changed=np.sum(v[:,6]!=w[:,6])
        assert changed>10
        flip.append(dict(n=len(v),device=dev,offers=int(active.sum()),different=int(changed)))
    put(CM/'exposure.json',dict(trials=pairs,reversal=flip))
def short(s,h,mode,link,n=4,steps=6,off=73991):
    s.current=h;s.select(mode,link)
    seed=setup(s,h,n,off,'enabled')
    y=s.run(np.arange(steps),steps,keep=True)
    y.update(weight=s.host(s.weight),bodies=s.host(s.report).copy(),movement=s.host(s.expenditure[:steps]),
       exposure=s.host(s.evasion[:steps]),transfer=s.host(s.transfer[:steps]),funds=s.host(s.receipts[:steps]))
    # Context fields for inactive actors may contain old device data. Check only observed quantities.
    y.pop('bodies');y.pop('weight')
    m=y['movement']
    assert not m[...,15].any()
    np.testing.assert_array_equal(m[...,0],y['qc'][...,:2].sum(2))
    for k in range(2):
        assert np.array_equal(y['snapshot'][...,FIELDS[('focal','rival')[k]+'.pursue']].sum(2),m[:,:,k,2])
    return y
def replay():
    from axis_trial import compare
    a,b=Direct(False),Direct(True)
    out=[]
    for i,(mode,h,link) in enumerate([
        ('active',condition_cm(),'attached'),
        ('silent_F',condition_cm(library=0,lag=.5),'borrowed'),
        ('paid_F',condition_cm(library=1,lag=1.,law=2),'attached'),
        ('silent_B',condition_cm(step=.25,fee=.05,course=45.),'borrowed'),
        ('paid_B',condition_cm(cue=1.,travel=1.,law=1,benefit=True),'attached')]):
        x=short(a,h,mode,link);y=short(b,h,mode,link)
        terms,err=compare(x,y,False)
        out.append(dict(i=i,policy=mode,link=link,physical=h['physical'],paths=int(x['movement'][...,2].sum()),
            terms=terms,error=err))
        print('CM1 paired',i,terms,err,flush=True)
    checks=[]
    # At zero update a fake arm assignment cannot influence behavior. At constant z switching
    # target identity cannot affect exposure to any particular bias.
    for k in [a,b]:
        for h1,h2,mode,l1,l2 in [
            (condition_cm(z=.75,sigma=0.),condition_cm(z=.75,sigma=0.),'active','attached','borrowed'),
            (condition_cm(),condition_cm(extras={'fake':1.}),'paid_B','attached','attached'),
            (condition_cm(library=0),condition_cm(library=0,course=55.,cue=1.),'active','attached','attached')]:
            x=short(k,h1,mode,l1);y=short(k,h2,mode,l2)
            terms,err=compare(x,y,True)
            checks.append(dict(dev=k.device,n=terms,error=err))
    put(CM/'equivalence.json',dict(paired=out,nulls=checks))
if __name__=='__main__':
    c_checks()
    replay()