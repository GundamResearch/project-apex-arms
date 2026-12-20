"""BP8. Unconditional binary results, paired survival classes and components of adaptation."""
from sweep_repeat import *
from sweep_score import prepared,paired,rowdiff,KEYS_BP7,t,pd,writegzip
def excess(a,b,q):
    r=rowdiff(a,b)
    h=t.isf(.025/q,r['n']-1)*r['mcse'] if r['n']>1 else np.nan
    return r|dict(t_family=q,simul_t_lo=r['delta']-h,simul_t_hi=r['delta']+h)
def repeat_scores(folder=FOLLOW):
    x,y,d,headers=prepared(folder=folder)
    assert x['plan']['cells']==repeat_plan()['cells']
    rows=[];parts=[];sum0=[];summary=[]
    for j in (0,3):
        B=y['F_persist'][j]>0
        for i in (j+1,j+2):
            a=d.iloc[i];b=d.iloc[j]
            assert headers[i]['start']==headers[j]['start'] and headers[i]['end']==headers[j]['end']
            key=dict(cell=i,ref=j,id=int(a.id),arm=a.arm)
            A=y['F_persist'][i]>0
            for k in ['jointly_ratio','F_persist','assisted_ratio','arm_short','arm_low','jointly_geo','jointly_absolute_ratio']:
                q=8 if k in ('F_persist','jointly_ratio') else 20
                rows.append(key|dict(outcome=k)|paired(y[k][i],y[k][j],q))
                if k=='jointly_ratio' and i==j+2:
                    rows.append(key|dict(outcome=k)|paired(y[k][i],y[k][j],2))
            for k in ['arm','flex','arc','grip']:
                for term in TXNAMES:
                    zz=y['d_'+k+'_'+term]
                    parts.append(key|dict(gene=k,source=term)|excess(zz[i],zz[j],16 if term=='selection' else 80))
            for label,m in [('assignment',np.ones_like(A)),('both',A&B),('only_on',A&~B),('only_off',B&~A),('neither',~A&~B)]:
                g=key|dict(group=label,n=int(m.sum()))
                for k in list(dict.fromkeys(KEYS_BP7+['joint_arm_end','joint_contact_end','F_sweep_seen','F_sweep_all','F_J','F_end'])):
                    r=rowdiff(y[k][i,m],y[k][j,m]);r['observed']=r.pop('n')
                    sum0.append(g|dict(outcome=k)|r)
            for z in ([i,j] if i==j+1 else [i]):
                available=y['F_persist'][z]>0
                v=y['joint_arm_and_area'][z]
                counts=x['derived'][z,:,Endpoints.names.index('arm_and_area')]
                adult=y['F_adult'][z]
                strong=y['jointly_ratio'][z]>0
                assert np.all(counts<=adult) and not np.any(available&(adult==0))
                summary.append(dict(id=int(a.id),cell=z,arm=d.iloc[z].arm,n=len(v),survive=available.sum(),joint=strong.sum(),
                   short=y['arm_short'][z].sum(),low=y['arm_low'][z].sum(),joint_and_none=(strong&(counts==0)).sum(),
                   joint_below_half=(strong&(v<.5)).sum(),joint_survivors=strong[available].mean(),
                   survivor_mean=v[available].mean(),prevalence_all=np.where(available,v,0.).mean(),
                   individuals=adult[available].sum(),strong_individuals=counts[available].sum(),
                   weighted=counts[available].sum()/adult[available].sum()))
    r=pd.DataFrame(rows);r.to_csv(folder/'effects.csv',index=False)
    p=pd.DataFrame(parts);p.to_csv(folder/'decomposition.csv',index=False)
    writegzip(pd.DataFrame(sum0),folder/'strata.csv.gz')
    summary=pd.DataFrame(summary).sort_values('cell');summary.to_csv(folder/'prevalence.csv',index=False)
    print(summary.round(5).to_string(index=False))
    print(r.query("family<=8")[['id','arm','outcome','success_a','success_b','win','loss','delta','exact_lo','exact_hi','family','adjusted']].round(6).to_string(index=False))
    print(p.query("source=='selection'")[['id','arm','gene','marginal1','marginal0','delta','simul_t_lo','simul_t_hi']].round(6).to_string(index=False))
    print(get(folder/'scope.json'))
if __name__=='__main__':repeat_scores()
