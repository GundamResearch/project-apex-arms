"""Test J. The effect of selective parent sampling by time window."""
from selection import *
ROOT_J=72589101
BLOCK_J=[335842719+1069*j for j in range(8)]
D=R/'transfer'
FULL=MANIP+['mass_balance']
def experiments():
    for length in [70,1120,2240,4480]:
        yield 'anchor',Trial(duration=length),1024,16,FULL
    for k in ['log','partial']:
        yield k,Trial(duration=4480,style=k),512,16,('return','equal','stay','mean_x','mass_balance')
    for b,s in enumerate(BLOCK_J):
        for j,w in enumerate(envelope(3,s)):
            yield f'world_{b}_{j}',Trial(w=w,duration=4480),64,16,('return','stay','mean_x','mass_balance')
def contrast(p,a,b,case,label):
    v=a.pivot(index='id',columns='branch',values=['N','a_x','a_h','a_z','biomass'])
    x=b.pivot(index='id',columns=['branch','arm'],values='post_N')
    alive=(x>0).astype(float)
    d=alive['selected','return'];u=alive['uniform','return']
    y=alive['selected','stay'];z=alive['uniform','stay']
    flag=(v['N','selected']>0)&(v['N','uniform']>0)
    f=a[a.branch=='selected'].set_index('id')
    q=a[a.branch=='uniform'].set_index('id')
    on=b[(b.branch=='selected')&(b.arm=='return')].set_index('id')
    r=dict(n=len(p),ncommon=int((p.N_pre>0).sum()),both_switch=int(flag.sum()),on_N=f.N.mean(),off_N=q.N.mean(),
       on_kg_cond=(M0*f.relative_kg).mean(),off_kg_cond=(M0*q.relative_kg).mean(),
       on_biomass=f.biomass.fillna(0).mean() if 'biomass' in f else 0.,off_biomass=q.biomass.fillna(0).mean() if 'biomass' in q else 0.,
       on_ax=f.a_x.mean(),off_ax=q.a_x.mean(),on_ah=f.a_h.mean(),off_ah=q.a_h.mean(),on_az=f.a_z.mean(),off_az=q.a_z.mean(),
       on_surv=d.sum(),off_surv=u.sum(),on_stay=y.sum(),off_stay=z.sum(),
       early_loss=int(((on.loss>0)&(on.loss<=60)).sum()),post_switch_loss=int((on.loss>0).sum()),
       shared_state_survival_gap=(u[flag]-d[flag]).mean(),
       work=int(p.pre_work.sum()+a.work.sum()+b.work.sum()),updates=int(p.pre_steps.sum()+a.steps.sum()+b.steps.sum()),
       paths=len(b),forks=len(a))
    checks={'count':v['N','selected']-v['N','uniform'],'prior_cost':u-d,
          'stay_cost':z-y,'interaction':u-d-z+y,'late_selection_gain':d-alive['selected','equal'] if ('selected','equal') in alive.columns else d*np.nan,
          'other_late_gain':u-alive['uniform','equal'] if ('uniform','equal') in alive.columns else u*np.nan}
    full=[]
    for arm in FULL:
        if ('selected',arm) not in x:continue
        probes=alive['selected',arm]
        checks[arm]=probes-d
        aa=b[(b.branch=='selected')&(b.arm==arm)].set_index('id')
        if arm=='mass_balance':
            v1=aa.initial_N*aa.initial_relative_kg;v2=f.N*f.relative_kg
            np.testing.assert_allclose(v1,v2,rtol=2e-12,atol=1.e-12,equal_nan=True)
            r['mass_changed']=int((aa.initial_N!=f.N).sum())
        for branch in BRANCHES:
            vv=b[(b.branch==branch)&(b.arm==arm)]
            if not len(vv):continue
            rows=dict(branch=branch,arm=arm,n=len(vv),survived=int((vv.loss<0).sum()),survival=(vv.loss<0).mean(),
                viable=int((vv.stop<0).sum()),loss_before=int((vv.loss==0).sum()),loss_during=int(((vv.loss>0)&(vv.loss<=case.duration)).sum()),
                lost_follow=int((vv.loss>case.duration).sum()))
            for period in ['initial','five','twenty','sixty','end','post']:
                for field in ['N','x','a_x','R','large_stock']:
                    name=period+'_'+field
                    rows[name]=vv[name].mean()
            full.append(rows)
    for k,pair in checks.items():
        e=paired(pair.dropna())
        for stat in ['mean','se','positive','negative']:r[k+'_'+stat]=e[stat]
    return r,full
def score(plan):
    rows=[];arms=[]
    for j,(label,c,n,size,wanted) in enumerate(plan):
        p,a,b=read(D,plan,j)
        row,z=contrast(p,a,b,c,label)
        meta=dict(case=j,label=label,style=c.style,duration=c.duration)
        rows.append(dict(**meta,**row))
        arms.extend([dict(**meta,**r) for r in z])
    d=pd.DataFrame(rows);v=pd.DataFrame(arms)
    d.to_csv(D/'summary.csv',index=False);v.to_csv(D/'arms.csv',index=False)
    a=d.query("label=='anchor'").set_index('duration')
    e=d[d.label.str.startswith('world_')].copy()
    x=a.loc[4480];y=a.loc[2240]
    profile=dict(J1=bool(x.on_N>1.3*x.off_N and x.prior_cost_mean>.25 and x.interaction_mean>.20),
        J2=bool(y.prior_cost_mean>.05 and y.late_selection_gain_mean>.15),
        J3=bool(x.mean_x_mean>.25 and x.mass_balance_mean>.15),
        J4=bool(e.prior_cost_mean.mean()>.04 and ((e.prior_cost_mean>.05)&(e.count_mean>0)).sum()>=12))
    profile['joint']=int(((e.prior_cost_mean>.05)&(e.count_mean>0)).sum())
    for k in ['prior_cost','count','interaction','mean_x','mass_balance']:
        g=e[k+'_mean'];block=e.label.str.split('_').str[1]
        profile[k]=dict(avg=g.mean(),p10=g.quantile(.1),median=g.median(),p90=g.quantile(.9),positive=int((g>0).sum()),negative=int((g<0).sum()),ties=int((g==0).sum()),se_block=g.groupby(block).mean().sem())
    put(D/'decisions.json',profile)
    print(d.iloc[:6][['label','duration','n','on_N','off_N','on_kg_cond','off_kg_cond','on_surv','off_surv','prior_cost_mean','late_selection_gain_mean','mean_x_mean','mass_balance_mean']].round(4).to_string(index=False))
    print(profile)
if __name__=='__main__':
    plan=list(experiments())
    if 'score' not in sys.argv:run(D,plan,ROOT_J,14)
    score(plan)