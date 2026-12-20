"""Report assignment-level outcomes and the exact opportunities credited with bracing."""
from pressure_panel import *
from sweep_repeat_score import prepared,paired,excess,rowdiff,KEYS_BP7,t,pd,writegzip
BTKEYS=['F_persist','jointly_ratio','d_arm_selection','d_flex_selection']
def pairs_pressure():
    for i in range(0,27,9):
        for a in (i+5,i+6):yield (a,i,'primary')
        for a in (i+1,i+2,i+3,i+4,i+7,i+8):yield (a,i,'validation')
        for a,b in ((i+6,i+5),(i+7,i+5),(i+8,i+6),(i+8,i+7)):
            yield (a,b,'sensitivity')
def pressure_scores():
    x,y,d,headers=prepared(folder=PRESS)
    assert x['plan']['cells']==program()['cells']
    mech=[];rows=[];checks=[];r0=[]
    for j,a in d.iterrows():
        k=j-j%9
        with np.load(PRESS/f'p{j:04d}.npz') as z:
            events=z['strength'];recheck=z['rechecks']
        assert len(recheck)==headers[j]['rechecks'] and events.shape==(len(x['first'][j]),264,len(APPEND))
        r0.append(dict(id=a.id,arm=a.arm,cell=j,calculated=headers[j]['call_count'],numerical=len(recheck),
                          uncertain=int(recheck[:,-1].sum())))
        for col,out in enumerate(APPEND):
            e=events[...,col]
            for lo,hi in [(0,264)]+list(zip(CUTS,CUTS[1:])):
                counts=e[:,lo:hi].sum(1)
                mech.append(dict(id=a.id,arm=a.arm,cell=j,category=out,lower=lo,upper=hi,n=len(e),total=counts.sum(),
                                seen=sum(counts>0),worlds_zero=sum(counts==0),mean=counts.mean(),median=np.median(counts),
                                q95=np.quantile(counts,.95)))
        # No admitted event implies an identical trajectory under the shared stream.
        before=x['first'][j,:,0]
        blank=before<0
        if j!=k:
            for l in ('adult','fate','effort','duration','initial','transmission','endpoint','terminal','derived','decision'):
                np.testing.assert_array_equal(x[l][j,blank],x[l][k,blank])
            count=events.sum(1)
            if a.policy=='expense':assert np.array_equal(count[:,1],y['F_grasped_all'][j])
            else:assert np.array_equal(count[:,-1],y['F_grasped_all'][j])
            checks.append(dict(id=a.id,arm=a.arm,cell=j,never=int(sum(blank)),at_least_one=int(sum(~blank)),
                    early=int(sum((before<32)&~blank)),changed=int(np.any(x['terminal'][j]!=x['terminal'][k],axis=(1,2)).sum())))
    pd.DataFrame(checks).to_csv(PRESS/'blank.csv',index=False)
    a0=pd.DataFrame(mech)
    a0.to_csv(PRESS/'filters.csv',index=False)
    pd.DataFrame(r0).to_csv(PRESS/'checked.csv',index=False)
    p=list(pairs_pressure())
    for i,j,label in p:
        a,b=d.iloc[i],d.iloc[j]
        assert headers[i]['start']==headers[j]['start'] and headers[i]['end']==headers[j]['end']
        key=dict(cell=i,ref=j,id=int(a.id),arm=a.arm,ref_name=b.arm,kind=label)
        q=sum(u==label for _,_,u in p)*4
        for k in list(dict.fromkeys(BTKEYS+KEYS_BP7+['joint_arm_end','joint_contact_end','F_J','F_end','F_injury','arm_low'])):
            u,v=y[k][i],y[k][j]
            stats=rowdiff(u,v,y['F_persist'][i],y['F_persist'][j])
            if k in BTKEYS[:2]:stats.update(paired(u,v,q))
            elif k in BTKEYS[2:]:stats.update(excess(u,v,q))
            rows.append(key|dict(outcome=k)|stats)
    df=pd.DataFrame(rows)
    writegzip(df,PRESS/'measured.csv.gz')
    main=df[df.outcome.isin(BTKEYS)]
    main.to_csv(PRESS/'tests.csv',index=False)
    print(get(PRESS/'scope.json'))
    print(main[main.kind=='primary'][['id','arm','outcome','marginal1','marginal0','delta','exact_lo','exact_hi','simul_t_lo','simul_t_hi']].round(5).to_string(index=False))
    print(a0[(a0.lower==0)&(a0.upper==264)].pivot(index=['id','arm'],columns='category',values='total').to_string())
if __name__=='__main__':pressure_scores()
