"""CM4. All locked contrasts and matched-key diagnostics."""
from live_score import *
from recurrence_panel import plan_repeat,BOTH
from evasion_score import result_ch,comparison_ch,estimands_ch,assess_ch
def build_repeat(z):
    v,_=result_ch(z,z['series_ch'])
    return {k:x.astype('d') for k,x in v.items()}
def audit_repeat(n=None,save=True):
    plan=plan_repeat();folder,sig=prepare(plan)
    n=n or plan['n']
    if save:assert n==plan['n']
    tests=estimands_ch('stress');family=6*len(tests)
    assert family==60
    raw=[];contrast=[];other=[];starts=None;error=0.
    for j in range(6):
        ref={};tab=plan['cells'][j*6]
        h=tab['h'];p=h['physical']
        target=dict(index=j,lag=p['action'],library=h['name'])
        for t,(mode,link) in enumerate(product(BOTH,LINK)):
            k=6*j+t;id=plan['cells'][k]
            assert (id['policy'],id['link'],id['condition'])==(mode,link,j)
            z,meta=collect(plan,n,folder,sig,k)
            test=[z['opening'],z['start'],z['evo'][:,0,:,[0,1,2,5,7,8,10]]]
            if starts is None:starts=test
            for x,y in zip(starts,test):np.testing.assert_array_equal(x,y)
            for i,(a,b) in enumerate(SLICES.values()):
                np.testing.assert_allclose(z['evo'][:,i].mean(0),z['series_ch'][a:b].mean(0),atol=5.e-12,rtol=5.e-14)
            ref[mode,link]=v=build_repeat(z)
            raw.append(dict(**target,cell=k,policy=mode,link=link,n=n,**{y:x.mean() for y,x in v.items()}))
        effects,r=comparison_ch(ref,BOTH);error=max(error,r)
        for y,k in tests:
            contrast.append(dict(**target,metric=y,contrast=k,**assess_ch(effects[y,k],y,family)))
        for (y,k),v in effects.items():
            other.append(dict(**target,metric=y,contrast=k,**assess_ch(v,y,1)))
        print('recurrence',j,n,h['name'],round(error,14),flush=True)
    assert len(contrast)==family
    if save:
        for k,rows in [('means',raw),('primary',contrast),('unscreened',other)]:dump(folder/(k+'.csv'),rows)
        put(folder/'crossed.json',dict(max_decomposition=error,n=n,comparisons=family,design=sig))
    df=pd.DataFrame(contrast)
    print(df[df.metric.isin(['late_X','persistence'])][['library','lag','contrast','metric','estimate','low','high']].round(6).to_string(index=False))
    return df
if __name__=='__main__':
    score_cm(plan_repeat())
    audit_repeat()