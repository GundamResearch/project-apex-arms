"""BQ6 | Estimate expression, selection and paired same-day recruit effects."""
from reaction_panel import *
from world_score import pack,emit,writegzip,safe
from window_scores import paired
from scipy.stats import t
def mean_ci(x,nc):
    values=x[np.isfinite(x)]
    n=len(values)
    if n<2:return dict(n=n,estimate=np.nan,mcse=np.nan,low=np.nan,high=np.nan,tests=nc)
    m=values.mean();se=values.std(ddof=1)/np.sqrt(n);d=t.isf(.025/nc,n-1)*se
    return dict(n=n,estimate=m,mcse=se,low=m-d,high=m+d,tests=nc)
def outcome(g):
    folder=BQ6/g
    x,y=pack(folder,True,('biology','projection','decision','transmission','initial','endpoint','duration','walls','trend'))
    z=x['biology'].copy()
    ok=y['F_persist']>0
    t0=x['transmission'].sum(2)
    err=max(abs(t0[...,:5].sum(-1)-t0[...,5]).max(),abs(x['endpoint']-x['initial']-t0[...,5]).max())
    assert err<1.e-10
    assert np.array_equal(z[:,:,-1,-1],y['F_adult'])
    np.testing.assert_array_equal(x['trend'][...,0],z[...,11])
    m=x['plan']['rep'];l=x['plan']['ticks'];w=len(x['info'])
    F=FIELDS0.index
    z[...,:-1]=safe(z[...,:-1],z[...,-1:])
    den=z[...,11];day=z[:,:,-1,:]
    forecasts=x['projection'][...,0]
    delta=forecasts[:,:,:,2,None]-forecasts[...,:2]
    for k in range(2):
        name=AXES[k+26]
        for i,what in enumerate(TXNAMES):y[name+'_'+what]=t0[:,:,k+26,i]
        y[name+'_end']=x['endpoint'][:,:,26+k]
        y[name+'_bound']=safe(x['walls'][:,:,k,0],y['F_end'])
        y[name+'_positive']=safe(x['walls'][:,:,k,1],y['F_end'])
        y[name+'_reaction']=np.where(ok,day[:,:,7+k]-day[:,:,5+k],np.nan)
        y[name+'_response']=day[:,:,7+k]-day[:,:,5+k]
        y[name+'_adult']=x['decision'][:,:,-1,k]
        y['projection_minus_'+ACTIONS[k]]=delta[:,:,-1,k]
        y['projection_conditional_'+ACTIONS[k]]=np.where(den[:,:,-1]>0.,delta[:,:,-1,k],np.nan)
    for i,k in enumerate(FIELDS0):y['end_'+k]=day[...,i]
    d=emit(folder,x,y)
    info=x['info'];requests=sum(get(folder/f'p{j:04d}.json')['feedback'] for j in range(w))
    record=x['metrics']|dict(counterfactual=requests,closure=err,mode=g)
    put(folder/'counts.json',record);print(record)
    control={(a.pattern,a.rule):a.cell for a in d.itertuples() if a.policy=='static'}
    effects=[];curves=[];comparisons=[];switches=[]
    for j,a in enumerate(d.itertuples()):
        ref=control[a.pattern,a.rule]
        label=dict(cell=j,pattern=a.pattern,rule=a.rule,policy=a.policy)
        if a.policy=='hidden':
            for k in ('terminal','adult','fate','trend','derived','projection'):
                np.testing.assert_array_equal(x[k][j],x[k][ref])
            np.testing.assert_array_equal(x['endpoint'][j,:,:26],x['endpoint'][ref,:,:26])
        if a.policy!='static':
            pair=paired(y['F_persist'][j],y['F_persist'][ref],w-len(control))
            comparisons.append(label|dict(control=ref)|pair)
        for i,feature in enumerate(('gain_slope','memory_slope')):
            for target in ('selection','reaction','response','end','positive','bound'):
                v=y[feature+'_'+target][j]
                effects.append(label|dict(outcome=target,feature=feature)|mean_ci(v,w*4))
        for it,t1 in enumerate(l):
            q=den[j,:,it]>0
            if not q.any():continue
            inter=label|dict(update=t1,alive=sum(q))
            inter.update({k:np.mean(z[j,q,it,i]) for i,k in enumerate(FIELDS0)})
            for k in (0,1):inter[AXES[26+k]]=x['decision'][j,q,it,k].mean()
            for k in ('kg_body','arm','learn','retain','social','detour','seen','matched','neural','fitness'):
                idx=TRAJECTORY.index('focal.'+k)
                inter['g_'+k]=np.mean(x['trend'][j,q,it,idx]/den[j,q,it])
            assert abs(inter['basal_gain']-inter['g_learn'])<1.e-6
            assert abs(inter['basal_retention']-inter['g_retain'])<1.e-6
            curves.append(inter)
        for p0,u in enumerate(PREVIEW):
            for k in (0,1):
                v=delta[j,:,p0,k]
                switches.append(label|dict(update=u,alternative=ACTIONS[k],
                    actual=forecasts[j,:,p0,2].mean(),counterfactual=forecasts[j,:,p0,k].mean())|mean_ci(v,w*2))
    table=pd.DataFrame(effects)
    table.to_csv(folder/'effects.csv',index=False)
    pd.DataFrame(comparisons).to_csv(folder/'pairs.csv',index=False)
    pd.DataFrame(switches).to_csv(folder/'evaluations.csv',index=False)
    writegzip(pd.DataFrame(curves),folder/'curves.csv.gz')
    print(d.query("rule=='standard'")[['pattern','policy','F_persist','gain_slope_selection','memory_slope_selection',
            'gain_slope_reaction','memory_slope_reaction','projection_minus_no_slope']].round(5).to_string(index=False))
    return d,table
if __name__=='__main__':outcome('main');outcome('extra')
