"""BP7. Matched histories including the first-change implication."""
from sweep_panel import *
from world_score import pack,emit,rowdiff,writegzip
from deploy_score import analyze
from window_scores import paired
from scipy.stats import t
import pandas as pd,numpy as np
KEYS_BP7=['jointly_ratio','F_persist','assisted_ratio','arm_short','jointly_geo','jointly_absolute_ratio',
          'F_use','F_L','F_A','F_G','F_kg_body','F_head','F_neck','F_crown','F_girth','F_prefer','F_detour','F_learn',
          'F_fitness','F_arm_use','F_load_response','F_per24','joint_strong_contacts','joint_arm_and_area',
          'd_arm_selection','d_flex_selection','d_arc_selection','d_grip_selection','d_arm_total','d_flex_total']
def labels(d):
    return {(int(a.test),a.arm,a.mode,a.use):int(a.cell) for a in d.itertuples()}
def prepared(extra=False,folder=None):
    if folder is None:folder=TEST if extra else MAIN
    x,y=pack(folder,True,('duration','transmission','initial','endpoint','decision','stage_counts','first','certified'))
    err=analyze(x,y)
    counts=x['stage_counts'].astype('f8').sum(axis=2)
    for g,i in [('F',0),('R',1)]:
        prop=counts[:,:,i,:6].sum(2)
        y[g+'_proposals']=prop
        y[g+'_grasped_all']=counts[:,:,i,6]
        y[g+'_sweep_all']=counts[:,:,i,5]
        y[g+'_sweep_seen']=(counts[:,:,i,5]>0).astype(float)
        y[g+'_force_sum_pass']=counts[:,:,i,7]
        y[g+'_first_certificate']=np.where(x['first'][:,:,i]<0,np.nan,x['first'][:,:,i])
        assert np.array_equal(counts[:,:,i,5],x['certified'][...,i].sum(2))
    d=emit(folder,x,y)
    assert len(labels(d))==len(d)
    header=[get(folder/f'p{j:04d}.json') for j in range(len(d))]
    for u in header:assert u['check']<=1.e-10
    sizes={k:sum(a[k] for a in header) for k in ['checks','requests','qualified','recorded','replays']}
    sizes.update(x['metrics'],max_replays=max(a['maximum'] for a in header),account=err)
    put(folder/'scope.json',sizes)
    return x,y,d,header
def audit(x,y,d,headers):
    checks=[]
    for ident,v in d.groupby('test'):
        lookup={k:int(j) for k,j in zip(v.arm,v.cell)}
        off=lookup['off']
        for u,h in [('medium','watch'),('liberal','widewatch')]:
            j=lookup[u];k=lookup[h]
            ix=x['first'][k,:,0];active=x['first'][j,:,0]
            np.testing.assert_array_equal(ix,active)
            zero=ix<0
            # Full ghost intervention must reproduce the disabled anatomical response
            # exactly, not merely have a similar outcome distribution.
            for key in ['adult','terminal','fate','bounds','effort','derived','duration','transmission','initial','endpoint','decision']:
                np.testing.assert_array_equal(x[key][k],x[key][off])
                np.testing.assert_array_equal(x[key][j,zero],x[key][off,zero])
            n0=sum(zero)
            changed=np.any(x['terminal'][j]!=x['terminal'][off],axis=(1,2))
            affected=(y['jointly_ratio'][j]!=y['jointly_ratio'][off])
            checks.append(dict(test=int(ident),setting=int(d.iloc[j].id),case=d.iloc[j]['case'],gate=u,
                keys=len(ix),no_grip=n0,grip=sum(~zero),changed_end=sum(changed),joint_changes=sum(affected),
                first_at_32=sum((ix>=0)&(ix<32)),first_80=sum((ix>=0)&(ix<80)),
                mismatch=int(sum(changed&zero)),opportunities=int(y['F_sweep_all'][k].sum()),
                relaxed_sum=int(y['F_force_sum_pass'][k].sum()),intervened=int(y['F_grasped_all'][j].sum())))
            assert not np.any(changed&zero)
    r=pd.DataFrame(checks)
    r.to_csv(MAIN/'implication.csv',index=False)
    print(r[['test','gate','keys','no_grip','grip','changed_end','joint_changes','intervened']].to_string(index=False))
def comparisons(d,other=False):
    for (test,cell),x in d.groupby(['test','arm'] if other else ['test','rival']):
        ref={(k.mode,k.use):int(k.cell) for k in x.itertuples()}
        if other:
            for (mode,u),i in ref.items():
                if u!='on':continue
                j=ref[mode if cell=='both' else 'medium','off']
                yield (i,j,'control')
        else:
            for (a,b) in [('bare','off'),('upper','off'),('medium','off'),('liberal','off'),
                          ('medium','upper'),('liberal','medium'),('liberal','bare')]:
                yield ref[a,'on'],ref[b,'on' if b!='off' else 'off'],'base' if b=='off' else 'gates'
def metrics(extra=False):
    x,y,d,h=prepared(extra)
    if not extra:audit(x,y,d,h)
    folder=TEST if extra else MAIN
    pairs=list(comparisons(d,extra))
    rows=[]
    for i,j,pair in pairs:
        a,b=d.iloc[i],d.iloc[j]
        q=sum(v==pair for _,_,v in pairs)
        assert h[i]['start']==h[j]['start'] and h[i]['end']==h[j]['end']
        key=dict(test=int(a.test),model=a.arm,label=pair,setting=int(a.id),case=a['case'],first=a['mode'],second=b['mode'],
               cell=i,reference=j,control=a.control,group=a.guild,ref_use=b.use)
        for k in KEYS_BP7:
            res=rowdiff(y[k][i],y[k][j],y['F_persist'][i],y['F_persist'][j])
            if k in KEYS_BP7[:6]:
                res.update(paired(y[k][i],y[k][j],q))
            elif k in ('d_arm_selection','d_flex_selection','d_arc_selection','d_grip_selection'):
                # Simultaneous over all settings, contrasts and four evolutionary coordinates.
                w=t.isf(.025/(q*4),res['n']-1)*res['mcse']
                res.update(simul_t_lo=res['delta']-w,simul_t_hi=res['delta']+w)
            rows.append(key|dict(outcome=k)|res)
    p=pd.DataFrame(rows)
    writegzip(p,folder/'differences.csv.gz')
    table=p.query("outcome=='jointly_ratio'").copy()
    table.to_csv(folder/'arm.csv',index=False)
    print(get(folder/'scope.json'))
    print(table.loc[table.label!='gates',['test','setting','case','model','first','delta','marginal1','marginal0','adjusted']].iloc[:30].round(5).to_string(index=False))
    return d,p
if __name__=='__main__':metrics();metrics(True)
