"""AD scoring. Every animal in the guide is retrieved from a saved patch.
Means of patches give the same weight to every extant population.
"""
from atlas import *
from limb_budget import true_body
from mechanics import H0,D0,F0
from population import COARSE
from io_apex import dump
import warnings
from time import perf_counter
def average(x):return float(np.mean(x)) if len(x) else np.nan
def se(x):return np.std(x,ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.nan
def key(i,c,k,h):
    return dict(case=i,**c.row(),arm=ARMS[k],history=c.histories[h])
def values(c,hist):
    v=profiles(c.f,'log')
    active=hist
    return np.r_[np.tile(v['fixed'][0],(3,1)),v[active],np.tile(v['fixed'][0],(3,1))]
def describe(i,c,k,h,Y):
    t=c.times()
    N=Y[:,:,0]
    count=(N>0).sum(0)
    live=count>0
    np.testing.assert_array_equal(N>0,np.isfinite(Y[:,:,1]))
    assert not np.any(np.diff((N>0).astype(int),axis=1)>0)
    levels=values(c,c.histories[h])
    assert len(levels)==len(t)
    axis=np.linspace(0.,1.,levels.shape[1])
    # Distribution across surviving population means. Never pool bodies.
    mu=np.full((len(t),len(MEASURE)-1),np.nan)
    q=np.full((len(t),5,3),np.nan)
    kg=np.full((len(t),3),np.nan)
    sd=np.full((len(t),3),np.nan)
    enough=count>1
    mu[live]=np.nanmean(Y[:,live,1:],0)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        q[live]=np.nanpercentile(Y[:,live,1:4],[5,25,50,75,95],axis=0).transpose(1,0,2)
        kg[live]=M0*np.nanpercentile(Y[:,live,4],[5,50,95],axis=0).T
        if enough.any():sd[enough]=np.nanstd(Y[:,enough,1:4],ddof=1,axis=0)/np.sqrt(count[enough,None])
    x,h0,z=Y[:,:,1],Y[:,:,2],Y[:,:,3]
    bins=COARSE.bounds()
    latent=np.logical_or.reduce([(Y[:,:,6+j]<bounds[0])|(Y[:,:,6+j]>bounds[1]) for j,bounds in enumerate(bins[:3])])
    log_length=z+(1/3+c.w.distal)*x
    absolute_head=h0+x/3
    edge=Y[:,:,MEASURE.index('edge')]
    rows=[]
    base=key(i,c,k,h)
    for l,step in enumerate(t):
        k0=levels[l]
        event='pulse' if 2<l<=len(t)-4 else ('recovery' if l>len(t)-4 else 'before')
        avg=mu[l]
        r=dict(**base,step=step,block=l-2,lag=step-PRE-c.join,segment=event,position=k0@axis/k0.sum(),capacity_scale=k0.sum(),
            alive=int(count[l]),N=float(N[:,l].mean()),n_larger=int((x[:,l]>0).sum()),n_z_positive=int((z[:,l]>0).sum()),
            n_actually_longer=int((log_length[:,l]>0).sum()),n_head_wider=int((absolute_head[:,l]>0).sum()),
            n_edge_gt05=int((edge[:,l]>.05).sum()),n_latent_outside=int(latent[:,l].sum()),
            **dict(zip(MEASURE[1:],avg)),kg=avg[3]*M0,geometric=M0*np.exp(avg[0]),
            kg05=kg[l,0],kg50=kg[l,1],kg95=kg[l,2],log_raw_leg=avg[2]+(1/3+c.w.distal)*avg[0],
            log_ratio_leg=avg[2]+c.w.distal*avg[0],log_raw_head=avg[0]/3+avg[1])
        for j,m in enumerate('xhz'):
            r[f'se_{m}']=sd[l,j]
            for z0,val in zip([5,25,50,75,95],q[l,:,j]):r[m+str(z0)]=val
        rows.append(r)
    return rows
def representative(i,c,k,h,Y):
    m=Y[:,-4]
    live=np.flatnonzero(m[:,0]>0)
    if len(live)==0 or not c.save():return None
    traits=m[live,1:4]
    def nearest(x):
        scale=x.std(0)
        d=np.linalg.norm((x-x.mean(0))/np.maximum(scale,1.e-12),axis=1)
        return int(d.argmin()),float(d.min())
    j,patch_d=nearest(traits)
    r=int(live[j])
    a=animals(i,r,k,h)
    np.testing.assert_allclose(a.mean(0),traits[j],atol=3.e-14)
    np.testing.assert_allclose(np.mean(np.exp(a[:,0])),m[r,4],atol=3.e-14)
    b,d=nearest(a)
    chosen=a[None,b,:]
    values=true_body(c.w,chosen,c.budget,detail=True)
    x,h0,z=map(float,a[b])
    fixed=key(i,c,k,h)
    sim=prepare(c)[0][k]
    perf=sim.m.evaluate(chosen)[0,-6:]
    check=np.array([values[k0][0] for k0 in ['bite_N','turn_rel','bend_rel','support_rel','cot_J_kg_m','hip_m']])
    np.testing.assert_allclose(perf,check,rtol=2.e-12,atol=2.e-12)
    return dict(**fixed,step=c.join+PRE,patch=r,N=len(a),body=b,patch_distance=patch_d,body_distance=d,
        ref_mean_x=float(traits[:,0].mean()),ref_mean_h=float(traits[:,1].mean()),ref_mean_z=float(traits[:,2].mean()),
        x=x,h=h0,z=z,log_raw_leg=z+(1/3+c.w.distal)*x,log_raw_head=h0+x/3,s=np.exp(x/3),width=np.exp(h0),d=np.exp(z+c.w.distal*x),
        leg_to_femur=D0*np.exp(z+c.w.distal*x),cm_forward=values['cm'][0,0],cm_lateral=values['cm'][0,1],cm_height=values['cm'][0,2],
        **{name:v[0] for name,v in values.items() if v.ndim==1})
def compare(i,c,k,Y,rows):
    vals=[]
    for o in ('plus','minus'):
        a=o+'_order'
        if a not in c.histories:continue
        li=c.histories.index(a)
        for other in ['reverse','inside','average','fixed']:
            b=o+'_'+other if other!='fixed' else other
            if b not in c.histories:continue
            ri=c.histories.index(b)
            for l,lag in enumerate(STEPS):
                t=l-4
                z=Y[:,:,t,1];x=z[:,li];y=z[:,ri]
                good=np.isfinite(x+y)
                diff=(x-y)[good]
                A=rows[li][t];B=rows[ri][t]
                gap=A['x']-B['x']
                both_alive=min(A['alive'],B['alive'])>=.9*c.n
                few_edges=max(A['edge'],B['edge'])<=.05
                vals.append(dict(case=i,f=c.f,arm=ARMS[k],variant=c.variant,bin_length=c.steps,n=c.n,orientation=o,other=other,
                    lag=lag,alive_a=A['alive'],alive_b=B['alive'],kg_a=A['kg'],kg_b=B['kg'],x_a=A['x'],x_b=B['x'],edge_a=A['edge'],edge_b=B['edge'],
                    gap=gap,joint=int(good.sum()),joint_gap=average(diff),joint_se=se(diff),
                    valid=int(both_alive and few_edges),strong=int(abs(gap)>np.log(1.05)),passes=int(both_alive and few_edges and abs(gap)>np.log(1.05))))
    return vals
def one(i,save=True):
    c=design()[i]
    v,cost=read(i)
    rows=[];contrasts=[];bodies=[];diagnostics=[]
    for k in range(3):
        history=[]
        for h,name in enumerate(c.histories):
            Y=v[:,k,h]
            np.testing.assert_allclose(Y[:,:3],v[:,k,0,:3],atol=0.,rtol=0.,equal_nan=True)
            snaps=describe(i,c,k,h,Y)
            rows+=snaps;history.append(snaps)
            if save:
                b=representative(i,c,k,h,Y)
                if b:bodies.append(b)
            d=cost[:,k,h]
            diagnostics.append(dict(**key(i,c,k,h),updates=d[:,0].sum(),work=d[:,1].sum(),minN=d[:,2].min(),losses=(d[:,3]>=0).sum(),
                   mate_losses=(d[:,4]>=0).sum(),ever_edge_gt_05=int(np.any(Y[:,:,9]>.05,axis=1).sum()),
                   peak_conditional_edge=max([0.]+[s['edge'] for s in snaps if s['alive']>0]),
                   peak_n_latent_outside=max(s['n_latent_outside'] for s in snaps)))
        contrasts+=compare(i,c,k,v[:,k],history)
    return rows,contrasts,bodies,diagnostics
def summarize(t,r,diags):
    A=t[t.lag.eq(0)]
    F=A[A.history.eq('fixed')&A.variant.isin(['reference','transfer'])]
    U=F[F.world==-1].copy()
    U.to_csv(DEST/'stationary.csv',index=False)
    X=F[F.world>=0].pivot(index=['world','f'],columns='arm',values='x')
    keep=F[F.world>=0].pivot(index=['world','f'],columns='arm',values='alive')>=.90*48
    edges=F[F.world>=0].pivot(index=['world','f'],columns='arm',values='edge')<=.05
    X['retained']=keep.all(axis=1).astype(int)
    X['retained_no_edge']=(keep&edges).all(1).astype(int)
    X['complete']=X[['base','down','up']].notna().all(1).astype(int)
    for k in ['base','down','up']:X['positive_'+k]=(X[k]>0.).astype(int)
    X['all_up']=(X[['base','down','up']]>0.).all(1).astype(int)
    X['all_down']=(X[['base','down','up']]<0.).all(1).astype(int)
    X['opposite']=(X['down']*X['up']<0.).astype(int)
    X['directed']=((X['down']<0.)&(X['up']>0.)).astype(int)
    X['opposite_good']=X.opposite*X.retained_no_edge
    X.to_csv(DEST/'transfer.csv')
    s=X.drop(columns=['base','down','up']).groupby(level='f').sum()
    s.to_csv(DEST/'transfer_summary.csv')
    Y=A[A.variant.eq('reference')]
    y=Y.pivot(index=['f','history'],columns='arm',values='x')
    y['both_signs']=(y.down*y.up<0.).astype(int)
    y.to_csv(DEST/'reference.csv')
    timing=r.groupby(['bin_length','other','lag']).agg(designs=('case','size'),good=('valid','sum'),strong=('strong','sum'),
             passing=('passes','sum'),median_abs=('gap',lambda v:v.abs().median()),maximum=('gap',lambda v:v.abs().max()))
    timing.to_csv(DEST/'timing.csv')
    L=A[A.variant.isin(['torso','thigh'])].pivot(index=['f','arm'],columns='variant',values=['z','log_ratio_leg','log_raw_leg','log_raw_head','kg','x','alive','edge'])
    L.columns=['_'.join(z) for z in L.columns]
    L['oppose']=((L.z_torso>0)&(L.z_thigh<0)).astype(int)
    L.to_csv(DEST/'allocation.csv')
    leg=L.loc[L.index.get_level_values('f').isin([.5,.875])]
    Q=Y[Y.f.eq(.735)]
    status=dict(low_all_down=bool((U[U.f.eq(FS[0])].x<0).all()),high_all_up=bool((U[U.f.eq(FS[-1])].x>0).all()),
        mid_both_directions=int(y.loc[.735].both_signs.sum()),mid_timings=len(Q)//3,
        transfer_peak=bool(s.loc[.735,'opposite']>=s.opposite.max()),leg_opposite=int(leg.oppose.sum()),leg_cases=len(leg),
        branches=int(diags.n.sum()),updates=int(diags.updates.sum()),work=int(diags.work.sum()),barren=int(diags.mate_losses.sum()),
        losses=int(diags.losses.sum()),saved_edge_warnings=int(diags.ever_edge_gt_05.sum()),no_live_at_join=int(A.alive.eq(0).sum()))
    put(DEST/'decisions.json',status)
    print(status)
    print(U[U.arm=='base'][['f','kg','kg05','kg95','x','h','z','N','alive','edge']].round(4).to_string(index=False))
    print(s.to_string());print(timing.loc[36].round(4).to_string());print(leg[['z_torso','z_thigh','log_raw_leg_torso','log_raw_leg_thigh']].round(4))
def main():
    t=perf_counter();raw=[[] for _ in range(4)]
    for i,c in enumerate(design()):
        part=one(i)
        for l,k in zip(raw,part):l.extend(k)
        if i%10==0:print(i,round(perf_counter()-t,1),flush=True)
    rows,pairs,bodies,d=[pd.DataFrame(x) for x in raw]
    for target,x in [('history.csv.gz',rows),('order.csv',pairs),('specimens.csv',bodies),('work.csv',d)]:
        x.to_csv(DEST/target,index=False,compression={'method':'gzip','mtime':0} if target.endswith('.gz') else None)
    stages=rows[(rows.lag.isin(STEPS))|rows.step.eq(PRE)]
    stages.to_csv(DEST/'status.csv',index=False)
    summarize(stages,pairs,d)
if __name__=='__main__':main()
