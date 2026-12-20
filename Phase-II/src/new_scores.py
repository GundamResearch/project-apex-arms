"""BS3. Separate conditional signs, denominator, and equal-setting contributions."""
from new_capacity import *
from math import sqrt
import gc
def readfits():
    d=pd.read_csv(HOLD/'conditions.csv.gz');b=get(HOLD/'feasible.json')
    assert b['sha']==sha(HOLD/'feasible.npz') and b['csv']==sha(HOLD/'conditions.csv.gz')
    r=get(DIRECTORY/'plan.json')
    assert r==baseplan(len(d))
    book=sha(DIRECTORY/'plan.json')
    evidence=[];main=[]
    penalties=np.zeros((len(STUDY),3));counts=np.zeros((len(STUDY),3),dtype=int)
    failures=[];inversions=[]
    for start,f in paths_load(len(d)):
        t=get(f.with_suffix('.json'));assert t['start']==start and t['design']==book and t['sha']==sha(f)
        evidence.append(t)
        with np.load(f) as z:score=z['capacity']
        penalties=np.maximum(penalties,score[:,:,2:5].max(0))
        ok=(score[:,:,2:5].max(2)<1.e-6)&(score[:,:,6:].sum(2)>0)
        inside=ok&(score[:,:,0]>1.000001)
        outside=ok&(score[:,:,1]<.999999)
        assert not (inside&outside).any()
        counts[:,0]+=inside.sum(0)
        counts[:,1]+=outside.sum(0)
        counts[:,2]+=(~ok).sum(0)
        for i,j in np.argwhere(~(inside|outside)):
            failures.append(dict(index=start+i,task=STUDY[j],**dict(zip(METRIC,score[i,j]))))
        additions={}
        for k in STUDY:
            j=STUDY.index(k)
            additions[k]=inside[:,j];additions[k+'_miss']=~(inside[:,j]|outside[:,j])
            additions[k+'_strength']=score[:,j,0]
        for k in ('axial','rise','side','dive','reverse'):
            h=STUDY.index(k+'_full');g=STUDY.index(k+'_jaw')
            additions[k+'_extra']=inside[:,h]&outside[:,g]
            assert not (outside[:,h]&inside[:,g]).any()
        for a,b in [('axial_full','axial_raw'),('axial_raw','axial_free'),('axial_low','axial_full'),('axial_full','axial_high'),
                     ('axial_full','axial_jaw_x4'),('axial_full','axial_grip_x2')]:
            if (additions[a]&outside[:,STUDY.index(b)]).any():raise AssertionError((a,b))
            violations=additions[a+'_strength']-additions[b+'_strength']
            inversions.append(dict(block=start,small=a,big=b,peak=violations.max(),bad=sum(violations>1.e-6)))
        main.append(pd.DataFrame(additions))
    report=pd.DataFrame(dict(task=STUDY,inside=counts[:,0],outside=counts[:,1],ambiguous=len(d)-counts[:,:2].sum(1),
                             flags=counts[:,2],primal=penalties[:,0],dual=penalties[:,1],gap=penalties[:,2]))
    report.to_csv(DIRECTORY/'checks.csv',index=False)
    pd.DataFrame(failures,columns=['index','task']+METRIC).to_csv(DIRECTORY/'revisit.csv',index=False)
    subset=pd.DataFrame(inversions).groupby(['small','big']).agg(peak=('peak','max'),bad=('bad','sum'))
    subset.to_csv(DIRECTORY/'inequalities.csv')
    metrics=dict(n=len(d),tasks=len(STUDY)*len(d),diagnostics=penalties.max(0).tolist(),flagged=int(counts[:,2].sum()),
       ambiguous=len(failures),cpu_worker_s=sum(b['seconds'] for b in evidence),subset=int(subset.bad.sum()))
    put(DIRECTORY/'summary.json',metrics)
    print(metrics,flush=True)
    return pd.concat([d,pd.concat(main,ignore_index=True)],axis=1)
MATCH=['id','cell','case','tag','arm','family']
EXTRAS=[n+'_extra' for n in ['axial','rise','side','dive','reverse']]
INTEREST=['joint','nominal','mu1','gain','gap50','mu2']+STUDY+EXTRAS
def group_count(d):
    data=pd.read_csv(HOLD/'census.csv')
    d['joint']=True
    d['nominal']=d.scalar
    d['mu1']=d.mu_hands<1.
    d['gain']=d.mu1&(d.mu_jaw>1.)
    d['mu2']=d.mu_hands<2.
    d['gap50']=d.mu_hands<.5*d.mu_jaw
    records=[]
    for group in ['geometric','strict','tight']:
        active=d if group=='geometric' else d[d[group]]
        sums=active.groupby(MATCH)[INTEREST].sum().reset_index()
        merged=data.merge(sums,how='left',on=MATCH,validate='one_to_one').fillna(0)
        merged[INTEREST]=merged[INTEREST].astype(int)
        merged['screen']=group
        assert (merged.joint<=merged.sweep).all()
        assert group!='geometric' or (merged.joint==merged.sweep).all()
        records.append(merged)
    return pd.concat(records,ignore_index=True)
def report(x):
    summary=[]
    for ident,u in x.groupby(['case','tag','family','screen']):
        a=u[u.arm==1].sort_values('cell');b=u[u.arm==0].sort_values('cell')
        np.testing.assert_array_equal(a.cell.to_numpy(),b.cell.to_numpy())
        np.testing.assert_array_equal(a.intercept.to_numpy(),b.intercept.to_numpy())
        assert (a.intercept>0).all()
        row=dict(zip(['case','tag','family','screen'],ident))|dict(n=len(a),events=a.intercept.sum(),lives=a.lives.sum())
        for k in ['eligible','grip','scalar','open','sweep']+INTEREST:
            r=row|dict(key=k)
            rates=[]
            for name,z in [('initial',b),('expanded',a)]:
                p=(z[k]/z.intercept).to_numpy()
                r[name]=z[k].sum()
                r['rate_'+name]=p.mean()
                r['q50_'+name]=np.median(p)
                r['positive_'+name]=int((p>0).sum())
                rates.append(p)
            v=rates[1]-rates[0]
            r.update(effect=v.mean(),more=int((v>0).sum()),less=int((v<0).sum()),q10=np.quantile(v,.1),q90=np.quantile(v,.9))
            summary.append(r)
    return pd.DataFrame(summary)
def run():
    d=readfits()
    records=group_count(d)
    records.to_csv(DIRECTORY/'counts.csv',index=False)
    table=report(records)
    table.to_csv(DIRECTORY/'results.csv',index=False)
    x=table.query("case=='broad' & tag=='liberal' & family=='near' & screen=='strict'")
    print(x[['events','key','initial','expanded','rate_initial','rate_expanded','effect','more','less']].round(7).to_string(index=False))
    # Preserve a convenient key to all robust endpoint cases, validated numerically.
    q=d[(d.axial_full | d.axial_full_miss)&d.strict].copy()
    q['index_of_solution']=q.index
    q.to_csv(DIRECTORY/'passers.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
if __name__=='__main__':run()
