"""Force and pressure share the bite. A single minimum is evaluated within each of 18 matched tasks."""
from jaw_joint import *
import jaw_joint as jj
OUT=RES/'pressure'
PROT=ROOT/'docs/咬合双指标.md'
FIELDS=['capped_mean','p10','share5','loss5','speed','reach','invalid','median','raw_mean','force5','crown','pack']
def genome():
    ids,x,_=genotype()
    p=qmc.Sobol(4,scramble=True,seed=370303).random_base2(21)[:len(ids)*128].T
    p[0]=.94+p[0]*.23
    p[1]=.925+p[1]*.15
    p[2]=9+np.floor(p[2]*8)
    p[3]=.75+p[3]*.65
    return ids,x,p
def series(arm,idx,ctx):
    ids,x,p=ctx
    a=x[:,idx//128].copy() if arm=='J' else np.tile(X0[:,None],(1,len(idx)))
    a[23:27]=p[:,idx]
    return a
def quality(y,r2):
    floor=y/r2[:,None].clip(1)
    q10,q50=np.quantile(floor,[.1,.5],axis=1)
    return np.stack([np.mean(np.minimum(floor,1.1),axis=1),q10,(floor>1.05).mean(1),(floor<.95).mean(1),
      (floor==0).mean(1),q50,floor.mean(1),(y>1.05).mean(1)],axis=1)
def process(a,P,B):
    n=a.shape[1]
    data=np.full((n,len(FIELDS)),np.nan)
    geom,valid,other=query(a)
    data[:,4]=other[:,1];data[:,5]=other[:,0]
    data[:,10]=np.sqrt(geom[:,8]/(1.32*T0/.95))
    data[:,11]=a[25]/12*data[:,10]*.63/((1.30-.67*a[24])*a[1])
    go=valid&(data[:,4]>=.90)&(data[:,5]>=.99)
    if not go.any():return data,valid,go,0.
    y,tm=launch(geom[go],P,B)
    v=quality(y[0],data[go,10]**2)
    assert np.isfinite(v).all()
    data[go,:4]=v[:,:4];data[go,6:10]=v[:,4:]
    return data,valid,go,tm
def select(arm,data,eligible,ctx):
    ids,x,p=ctx
    sign=np.array([1,1,1,-1,1,1])
    order=np.flatnonzero(eligible)
    Y=data[order,:6]*sign
    print('front',arm,len(Y),flush=True)
    front=np.zeros(len(data),bool)
    front[order]=moocore.is_nondominated(Y,maximise=True,keep_weakly=False)
    print(arm,'front',int(front.sum()),flush=True)
    # Capturing restricted fronts explicitly means a point outside the restriction cannot take a slot.
    used=[];rows=[]
    m,lo,g,loss,speed,reach,invalid,mid,avg,f5,crown,pack=data.T
    for j,(lab,mask,priority) in enumerate([
        ('speed95',front&(speed>=.95),[m,lo,-invalid]),
        ('mean',front,[m,lo,-invalid]),
        ('frequency',front&(m>=1.),[g,m,lo]),
        ('no_slowing',front&(speed>=1.)&(reach>=1.),[m,lo,g]),
        ('lower',front&(m>=1.),[lo,m,g]),
        ('keep_teeth',eligible&(abs(p[0]-1.)<=.005)&(p[2]==12),[m,lo,g])]):
        mask=mask.copy()
        mask[used]=False
        fallback=False
        if not np.any(mask):
            assert lab in ('no_slowing','frequency','lower')
            mask=front.copy();mask[used]=False;fallback=True
            priority={'no_slowing':[np.minimum(reach,speed),m,lo],'frequency':[m,lo],'lower':[lo,m]}[lab]
        ix=np.flatnonzero(mask)
        seq=np.lexsort([ix]+[-v[ix] for v in reversed(priority)])
        ii=ix[seq[0]];used.append(ii)
        rows.append(dict(key=arm+str(j+1),arm=arm,rule=lab,proposal=ii,axial=int(ids[ii//128]) if arm=='J' else -1,
           fallback=fallback,front=bool(front[ii]),**dict(zip(FIELDS,data[ii])),**dict(zip(NAMES[23:27],p[:,ii]))))
    return rows,front
def train():
    OUT.mkdir(exist_ok=True)
    t=time.perf_counter()
    raw,ok,b=ensemble([370304],10);P=raw[ok];B=b[ok]
    ctx=genome();ids,x,p=ctx
    N=p.shape[1];assert N==1378944
    tally=[];locked=[];checks=[];speedlog=[]
    with Meter('pressure',.15) as mon:
        mon.stage='compile'
        z,_,_,_=process(X0[:,None],P,B);assert abs(z[0,0]-1.)<1.e-10
        for arm in ['T','J']:
            mon.stage=arm
            arr=np.empty((N,len(FIELDS)));valid=np.empty(N,bool);eligible=valid.copy()
            for i in range(0,N,16384):
                ix=np.arange(i,min(i+16384,N))
                a=series(arm,ix,ctx)
                data,v,go,tm=process(a,P,B)
                speedlog.append(dict(arm=arm,first=ix[0],n=len(ix),passed=int(go.sum()),kernel_ms=tm))
                pos=np.flatnonzero(go)
                if len(pos):
                    z=pos[len(pos)//3]
                    raw=paired_cpu(a[:,z],P,B)[0]
                    val=quality(raw[None],np.array([geometry(a[:,z])['radius']**2]))
                    err=np.max(abs(val[0]-data[z,[0,1,2,3,6,7,8,9]]))
                    assert err<1.e-9,(arm,i,z,err)
                    checks.append(dict(arm=arm,proposal=ix[z],max_abs=err))
                arr[ix]=data;valid[ix]=v;eligible[ix]=go
                if i%196608==0:print(arm,i,eligible[:ix[-1]+1].sum(),round(time.perf_counter()-t,1),flush=True)
            mon.stage=arm+'_front'
            sample,front=select(arm,arr,eligible,ctx)
            np.savez_compressed(OUT/(arm+'.npz'),metrics=arr,valid=valid,eligible=eligible,front=front,columns=FIELDS)
            locked+=sample
            exceed=eligible&(arr[:,0]>1.+1.e-10)
            cond=eligible&(arr[:,4]>=1.)&(arr[:,5]>=1.)
            row=dict(arm=arm,n=N,valid=valid.sum(),eligible=eligible.sum(),front=front.sum(),positive=exceed.sum(),
               fast_positive=(exceed&(arr[:,4]>=.95)).sum(),no_loss=cond.sum(),no_loss_positive=(exceed&cond).sum(),
               p10_positive=(eligible&(arr[:,1]>1.+1.e-10)).sum(),maximum=arr[eligible,0].max(),best_no_loss=arr[cond,0].max(),
               both5=(eligible&(arr[:,2]>.5)).sum())
            checkpoint('pressure_arm',**row);tally.append(row);print(row,flush=True)
    table(OUT/'selection.csv',locked)
    table(OUT/'arms.csv',tally);table(OUT/'checks.csv',checks);table(OUT/'times.csv',speedlog)
    np.savez_compressed(OUT/'design.npz',axial_ids=ids,teeth=p,draws=P,reference=B)
    dataA=np.load(OUT/'T.npz');dataB=np.load(OUT/'J.npz')
    pair=dataA['eligible']&dataB['eligible']
    diff=dataB['metrics'][pair,0]-dataA['metrics'][pair,0]
    n=int(sum(v['eligible'] for v in tally))
    r=dict(train_ok=len(P),total=N*2,eligible=n,draw_cases=n*len(P),evals=n*len(P)*18,
         joint=int(pair.sum()),both_gain=int((diff>1.e-10).sum()),both_loss=int((diff<-1.e-10).sum()),median_diff=np.median(diff),mean_diff=np.mean(diff),
         elapsed=time.perf_counter()-t,checks=len(checks),cpu_err=max(k['max_abs'] for k in checks),
         kernel_ms=sum(s['kernel_ms'] for s in speedlog),protocol=sha(PROT),selection=sha(OUT/'selection.csv'))
    writej(OUT/'train.json',r);checkpoint('pressure_train',**r);print(r)
if __name__=='__main__':train()