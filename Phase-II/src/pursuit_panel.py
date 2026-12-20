"""CL2. Scrambled integration of both future outcomes under an observed start."""
from pursuit import *
from pursuit_refine import refine
from pursuit_check import quadrature_bound
TRIALS=CL/'trials'
REPS=32
BEARINGS=(0.,-15.,15.,-45.,45.)+tuple(s*j for j in (3.,6.,9.,12.,18.,21.,24.,27.,30.,36.,54.,72.,90.) for s in (-1.,1.))
def menu(dense):
    if dense:return actions(angles=BEARINGS,throttle=(1.,.56,.30,.78))
    return actions(throttle=(1.,.56))
def seed(rep):return 7293301+rep*79
def fresh(rep,dense):return raw_points(14+int(dense),seed(rep))
def scenarios():
    return dict(base={},delay0=dict(lag=0.),delay1=dict(lag=.125),delay2=dict(lag=.25),delay3=dict(lag=.75),
        delay4=dict(lag=1.),coarse=dict(h=.25),fine=dict(h=.0625),finer=dict(h=.03125),finest=dict(h=.015625),
        box=dict(law=1),joint=dict(law=2),circle=dict(circle=True),pure=dict(rule=0),
        intercept=dict(rule=2),shortLead=dict(lead=.2),longLead=dict(lead=1.25),turnBrake=dict(slowdown=.45),
        feedbackSlow=dict(gain=1.55),feedbackFast=dict(gain=5.),jinkEarly=dict(reverse=.5),jinkLate=dict(reverse=1.5),
        littleTurn=dict(phi=(5.,30.)),deepTurn=dict(phi=(65.,120.)),startNear=dict(gap=(.05,1.)),startFar=dict(gap=(4.,10.)),
        wide=dict(offset=(-2.,2.)),centred=dict(offset=(0.,0.),heading=(0.,0.)),
        preyFast=dict(evade=(.65,.98)),preySlow=dict(evade=(0.,.36)),preySmall=dict(m=(150.,800.)),preyLarge=dict(m=(4500.,9000.)),
        smallTarget=dict(radius=.65),largeTarget=dict(radius=1.4),preyStiff=dict(qyaw=.6),preyAgile=dict(qyaw=1.6),
        slow=dict(v=.8),fast=dict(v=1.2),stiff=dict(yaw=.5),nimble=dict(yaw=1.5),
        retracted=dict(reach=.75),extended=dict(reach=1.12),weak=dict(force=.7),strong=dict(force=1.35),
        powerLow=dict(power=.55),powerHigh=dict(power=1.75),stopEarly=dict(horizon=2.),stopLate=dict(horizon=7.),
        adverse=dict(v=.8,force=.7,reach=.85,lag=.75,law=2),easy=dict(v=1.2,force=1.35,reach=1.05,lag=.25,law=1))
def setup(u,changes):
    pars=sector(u)
    args=changes.copy()
    for field,i in [('gap',3),('offset',4),('evade',6),('phi',7),('heading',8)]:
        if field in args:
            a,b=args.pop(field)
            pars[field]=a+(b-a)*u[:,i]
    if 'm' in args:
        a,b=args.pop('m')
        pars['m']=a*(b/a)**u[:,0]
    pars['prey_params'].update(radius=args.pop('radius',1.),yaw=args.pop('qyaw',1.))
    pars['hunter_params']={key:args.pop(key) for key in ('force','power','v','yaw','reach') if key in args}
    circular=args.pop('circle',False)
    horizon=args.pop('horizon',4.)
    x=design(**pars,**args)
    if circular:
        for j in [0,7]:x[:,j+2:j+4]=x[:,j+1,None]
    return x,horizon
def blob(name,r):return TRIALS/name/(str(r).zfill(2)+'.npz')
def packed(x):return np.packbits(x,axis=1,bitorder='little')
def decode(bits,dense):
    return np.unpackbits(bits,axis=1,count=len(menu(dense)),bitorder='little').reshape(len(bits),-1,2)
def subset(z):
    assert z.shape[1]==len(BEARINGS)*4
    return z[:,np.r_[0:5,len(BEARINGS):len(BEARINGS)+5]]
def open_sample(name,r,verify=True):
    path=blob(name,r);cert=get(path.with_suffix('.json'))
    if verify:assert cert['sha256']==sha(path)
    with np.load(path) as z:
        hit=decode(z['hit'],name=='base')
    return hit,cert
def compute(name,r,u=None,dense=None,save=True):
    t=perf_counter()
    if dense is None:dense=name=='base'
    if u is None:u=fresh(r,dense)
    x,horizon=setup(u,scenarios()[name])
    bound=quadrature_bound(x,horizon)
    assert bound<1.e-7
    m=menu(dense)
    sizes=max(1,375000//len(m))
    marked=[];maxima=[];dur=0.;issues=[];failed=0
    for k in range(0,len(x),sizes):
        sl=x[k:k+sizes]
        start=perf_counter();y=pursuit(sl,m,horizon);dur+=perf_counter()-start
        maxima.append(y[...,8:11].max((0,1)))
        hit=y[...,0].astype('u1')
        for i,j in zip(*np.where(y[...,12]>0.)):
            a=refine(sl[i],m[j],horizon)
            if a['answer']==1:hit[i,j]=1
            if a['answer']==-1:failed+=1
            issues.append(dict(row=int(k+i),arm=int(j),**a))
        if name=='delay0':
            assert (hit[:,0::2]==hit[:,:1]).all() and (hit[:,1::2]==hit[:,1:2]).all()
        marked.append(packed(hit))
    data=np.vstack(marked)
    issue=len({q['row'] for q in issues})
    rec=dict(name=name,params=scenarios()[name],horizon=horizon,r=r,seed=seed(r),n=len(x),
            counts=len(x)*len(m),maxima=np.max(maxima,axis=0).tolist(),bound=bound,initial=issue,unresolved=failed,
            witnesses=issues,seconds=perf_counter()-t,device_io_s=dur)
    if save:
        path=blob(name,r)
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix('.part.npz')
        np.savez_compressed(tmp,hit=data);tmp.replace(path)
        rec['sha256']=sha(path);put(path.with_suffix('.json'),rec)
    return rec
def run():
    info=model()
    done=0;paths=0;cases=scenarios();skips=0
    with Meter(1.) as met:
        for name in cases:
            met.active=name
            for r in range(REPS):
                path=blob(name,r)
                if path.with_suffix('.json').exists():
                    z,cert=open_sample(name,r)
                    assert cert['params']==cases[name] and cert['seed']==seed(r) and len(z)==2**(14+(name=='base'))
                    skips+=1
                    continue
                z=compute(name,r)
                done+=1;paths+=z['counts']
                if r%4==3:
                    print('CL',name,r+1,done,skips,paths,round(perf_counter()-met.t,2),z['initial'],z['unresolved'],flush=True)
    stats=met.stats();n=met.stamp.replace(':','').replace('+','_')
    put(CL/('meter_'+n+'.json'),dict(card=info,cases=done,paths=paths,prior=skips,device=stats))
    if met.records:dump(CL/('meter_'+n+'.csv'),met.records)
    print('CL complete',done,paths,skips,flush=True)
if __name__=='__main__':run()