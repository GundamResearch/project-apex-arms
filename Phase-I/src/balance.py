"""Iso-pitch continuation. Hold the first and second sagittal rigid-body moments constant.
Three outputs are solved for five independent axial variables; mineral/muscle ledgers close analytically.
This is a supplemental family built after the high failure rate of broad transfer was observed.
"""
from challenges import *
from scipy.stats import qmc
import moocore
BP=RES/'balance'
SEED=615892
def ledger(a):
    a[18]=1-(K[1]*(a[3]-1)+K[3]*(a[6]-1))/K[0]
    a[14]=1-U[0]*(a[13]-1)/U[1]
    return a
def moments3(a):
    """4 axial groups only. Independent verification uses all 25 parts later."""
    h,asp,n,t,j,mu,hb=a[[1,2,3,6,13,14,18]]
    m0=M[0]+K[0]*(hb-1)+U[0]*(j-1)
    m1=M[1]+K[1]*(n-1)+U[1]*(mu-1)
    m2=M[2];m3=M[3]+K[3]*(t-1)
    kg=[m0,m1,m2,m3]
    X=[2.5+1.3*n+(R[0][1][0]-3.8)*h,2.5+(R[1][1][0]-2.5)*n,R[2][1][0],-.68+(R[3][1][0]+.68)*t]
    leng=[h,n,1.,t];shape=[asp,1.,1.,1.]
    V=[np.sqrt(np.maximum(.1,kg[i]/M[i]/leng[i]/shape[i])) for i in range(4)]
    Z=[R[i][1][2]*V[i] for i in range(4)]
    mx=sum(k*x for k,x in zip(kg,X))/M[:4].sum()
    mz=sum(k*z for k,z in zip(kg,Z))/M[:4].sum()
    iy=sum(k*((x-mx)**2+(z-mz)**2+R[i][2][0,0]*leng[i]**2+R[i][2][2,2]*V[i]**2)
           for i,(k,x,z) in enumerate(zip(kg,X,Z)))
    return np.stack([mx,mz,iy/IREF[0,1,1]],axis=-1)
BASE=moments3(X0)
def solve(ns,js):
    count=len(ns);a=np.tile(X0[:,None],(1,count))
    a[3]=ns;a[13]=js
    # Linearized continuation near the reference, followed by damped Newton updates.
    a[1]=1-2.947*(ns-1)-.568*(js-1)
    a[2]=1+3.167*(ns-1)+4.137*(js-1)
    a[6]=1+.01435*(ns-1)+.01456*(js-1)
    indices=[1,2,6];delta=1.e-6
    for _ in range(8):
        f=moments3(ledger(a));diff=f-BASE
        J=[]
        for i in indices:
            x=a.copy();x[i]+=delta
            J.append((moments3(ledger(x))-f)/delta)
        J=np.stack(J,axis=2)
        regular=np.abs(np.linalg.det(J))>1.e-11
        inv=np.zeros_like(diff.T)
        inv[:,regular]=np.linalg.solve(J[regular],diff[regular,:,None])[:,:,0].T
        # Singular points are frozen and removed by the final residual & bounds test.
        a[indices]=np.clip(a[indices]-np.clip(inv,-.25,.25),.415,2.5)
    a=ledger(a)
    return a,abs(moments3(a)-BASE).max(1)
def choose():
    BP.mkdir(exist_ok=True)
    ns,j0=qmc.Sobol(2,scramble=True,seed=SEED).random_base2(15).T
    ns=.879+.242*ns;js=.775+.390*j0
    a,diff=solve(ns,js)
    valid=(diff<1e-9)&(a>=LOW[:,None]).all(0)&(a<=HIGH[:,None]).all(0)
    indices=np.flatnonzero(valid)
    x=a[:,indices]
    q=evaluate(x,detail=True);refq=evaluate(X0,detail=True)
    # Keep the same dental positions, tooth count and lever parameter.
    assert (x[23:]==X0[23:,None]).all()
    bite=q['bite']/refq['bite'];reach=q['reach']/refq['reach'];fast=refq['close_s']/q['close_s']
    strength=q['neck']/refq['neck'];yaw=refq['yaw']/q['yaw']
    # Reject open-jaw strain outside 0.36 at the common 35 cm holdout clearance too.
    wide=2*np.arcsin(.35/(2*q['out5']))*.29*q['arm']/(.3741111*q['lf'])
    check=(q['feasible']>=1.)&(wide<=.36)
    X=np.stack([bite,reach,fast,strength,yaw])
    proper=np.flatnonzero(check);front=np.zeros(len(indices),bool)
    front[proper]=moocore.is_nondominated(X[:,proper].T,maximise=True,keep_weakly=False)
    gain=(bite>=1.05)&(reach>=.98)&(fast>=.90)&(q['neck']>=1.01)&check
    print('in bounds, feasible, front, gain',len(indices),len(proper),front.sum(),gain.sum(),flush=True)
    # Verify first and second moments independently in Cartesian space for every feasible design.
    err=[]
    for sub in np.array_split(proper,8):
        r=collect(x[:,sub])
        err.append([abs(r['P'][:,0,0]-STATIC[0,0]).max(),abs(r['P'][:,0,2]-STATIC[0,2]).max(),abs(r['I'][:,0,1,1]-IREF[0,1,1]).max(),
                      abs(r['M'].sum(1)-M0).max(),abs(r['P'][:,0,1]-STATIC[0,1]).max()])
    err=np.max(err,0)
    assert max(err[:4])<1.e-5,err
    # Select a common 256-point panel. Cover high bite, range, packing and random controls.
    # Strata are disjoint. The diverse subset is maximin in normalized design variables.
    picked=[];reason=[]
    def add(group,ids,k):
        cnt=0
        for i in ids:
            if int(i) in picked:continue
            picked.append(int(i));reason.append(group);cnt+=1
            if cnt==k:break
    def ranked(group,rule,score,k):
        p=np.flatnonzero(rule&check);add(group,p[np.argsort(-score[p],kind='stable')],k)
    ranked('bite',gain,bite,24)
    ranked('bite_relaxed',(reach>=.95)&(fast>=.86),bite,24)
    ranked('bite_only',front,bite,12)
    ranked('neck',front,strength,10)
    ranked('reach',front,reach,10)
    ranked('balance',front,np.minimum.reduce([bite,fast,reach])+.15*(bite+reach+fast),16)
    add('random',np.random.default_rng(SEED+97).permutation(proper),48)
    Xdist=((x[[1,2,3,13]]-1.)/np.array([.30,.43,.115,.20])[:,None]).T
    distances=np.full(len(indices),np.inf)
    def update(i):
        np.minimum(distances,((Xdist-Xdist[i])**2).sum(1),out=distances)
    for i in picked:update(i)
    while len(picked)<256:
        i=int(proper[np.argmax(distances[proper])]);add('spread',[i],1);update(i)
    v=np.array(picked)
    np.savez_compressed(BP/'pool.npz',A=a,diff=diff,converged_in_bounds=valid,index=indices,X=X,feasible=check,front=front,gain=gain,panel=indices[v])
    rows=[dict(key=f'B{indices[i]:05d}',ix=indices[i],group=group,bite_ratio=bite[i],reach_ratio=reach[i],closing_rate_ratio=fast[i],
                 neck=q['neck'][i],yaw_ratio=yaw[i],head_length=x[1,i],head_aspect=x[2,i],neck_length=x[3,i],tail_length=x[6,i],
                 jaw_muscle=x[13,i],neck_muscle=x[14,i],head_bone=x[18,i],strain35=wide[i]) for group,i in zip(reason,picked)]
    table(BP/'panel.csv',rows)
    info=dict(seed=SEED,proposed=len(ns),in_bounds=len(indices),valid=len(proper),pareto=front.sum(),conditional=gain.sum(),indices=len(rows),
           maxerr_x_z_Iy_mass_y=err,minmax_solutions={str(i):[x[i,proper].min(),x[i,proper].max()] for i in [1,2,3,6,13,14,18]})
    print('checks',info['maxerr_x_z_Iy_mass_y'],rows[0],flush=True)
    writej(BP/'plan.json',info);checkpoint('balance-plan',**info)
def panel():
    src=np.load(BP/'pool.npz')
    X=src['A']
    d=readtab(BP/'panel.csv')
    base=animals()
    group={}
    for code,(a,o) in base.items():
        for row in d:
            v=X[:,int(row['ix'])].copy();v[19:22]=a[19:22]
            assert abs(evaluate(v,detail=True)['shape']['mass']-M0)<1e-6
            group[code+'_'+row['key']]=v,o
    return group,d
def trials():
    data,rows=panel()
    t=time.perf_counter()
    meta={v['key']:v for v in rows}
    def job(tag,phase,mode='local',long=False):
        a,opts=data[tag]
        return (a,tag,BP/phase,10. if long else 0.,50 if long else 0,dict(solver=mode,threshold=400.,**opts))
    with Meter('balance',.25) as mon:
        mon.stage='two'
        short=group_jobs([job(tag,'two') for tag in data],BP/'short.csv',16)
        keep=[]
        for shape in animals():
            rs=[r for r in short if r['tag'].startswith(shape+'_') and r['pass'] and abs(r['mean_mps']/5.56-1.)<.03]
            for v in rs:
                b=meta[v['tag'].split('_')[-1]]
                v['value']=float(b['bite_ratio'])*min(float(b['reach_ratio']),1.)**2*min(1.,float(b['closing_rate_ratio'])/.9)
            lists=[sorted(rs,key=lambda r:-r['value']),sorted(rs,key=lambda r:r['peak_MPa']),sorted(rs,key=lambda r:r['mechanical_COT'])]
            for rule,k in zip(lists,[14,5,5]):
                keep.extend(r['tag'].split('_')[-1] for r in rule[:k])
        # A common union for all three structures, so the long-run allocations stay equal.
        keep=sorted(set(keep))
        print('short',len(short),'long common',len(keep),flush=True)
        writej(BP/'selection.json',dict(keys=keep))
        results={}
        for m in MODES:
            mon.stage=m
            jobs=[job(shape+'_'+v,'ten_'+m,m,True) for shape in animals() for v in keep]
            results[m]=group_jobs(jobs,BP/f'long_{m}.csv',16) if jobs else []
    paired=[]
    for p,l in zip(results['published'],results['local']):
        assert p['tag']==l['tag']
        s,k=p['tag'].split('_')
        ok=p['pass'] and l['pass'] and abs(l['mean_mps']/5.56-1.)<.03
        paired.append(dict(tag=p['tag'],shape=s,pass_both=ok,published=p.get('peak_MPa'),local=l.get('peak_MPa'),
                      end_s=min(l['time_s'],p['time_s']),speed=l.get('mean_mps'),mechanical=l.get('mechanical_COT'),**meta[k]))
    if paired:table(BP/'paired.csv',paired)
    stats=dict(short=len(short),long=len(paired)*2,steps=int(sum(r['steps'] for r in short+results['published']+results['local'])),
              short_pass={},long_pass={},common=len(keep),seconds=time.perf_counter()-t)
    for shape in animals():
        stats['short_pass'][shape]=sum(r['pass'] and r['tag'].startswith(shape+'_') for r in short)
        stats['long_pass'][shape]=sum(r['pass_both'] and r['shape']==shape for r in paired)
    writej(BP/'trials.json',stats);print(stats);checkpoint('balance-ode',**stats)
if __name__=='__main__':
    if '--reuse' not in sys.argv:choose()
    if '--plan' not in sys.argv:trials()
