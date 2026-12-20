"""BS4. Numerical bounds and the correct opportunity denominators."""
from error_panel import *
from collections import defaultdict
def load(d):
    sig=sha(STRESS/'plan.json');items=defaultdict(list);logs=[]
    for k,f,ids in chunks(d):
        b=get(f.with_suffix('.json'))
        assert b['design']==sig and b['sha']==sha(f)
        logs.append(b)
        with np.load(f) as a:
            np.testing.assert_array_equal(a['ids'],ids)
            items[k].append((ids,a['solutions']))
    records={k:(np.concatenate([x[0] for x in v]),np.vstack([x[1] for x in v])) for k,v in items.items()}
    err=np.max([q['peak'] for q in logs],axis=0)
    return records,dict(tasks=int(sum(b['tasks'] for b in logs)),peak=err.tolist(),worker_s=sum(b['seconds'] for b in logs))
def classify(records):
    problems=[]
    for k,(ids,v) in records.items():
        bad=(v[...,2:5].max(2)>1.e-6)|(v[...,6:].sum(2)==0)
        border=(v[...,0]<=1.000001)&(v[...,1]>=.999999)
        for i,j in np.argwhere(bad|border):
            row=dict(index=int(ids[i]),section=k,key=tags(k)[j],border=int(border[i,j]),flag=int(bad[i,j]))
            problems.append(row|dict(zip(METRIC,v[i,j])))
    pd.DataFrame(problems,columns=['index','section','key','border','flag']+METRIC).to_csv(STRESS/'review.csv',index=False)
    return dict(review=len(problems),border=sum(p['border'] for p in problems),flag=sum(p['flag'] for p in problems))
def sphere(v):
    a=axes()[:,:3]
    # Radial vertices with positive operational allowance, using only numerically
    # converged primal estimates. Report as numerical polytope estimates.
    lows=[];highs=[];worst=[];points=[]
    for x in v:
        ok=(x[:,2:5].max(1)<=1.e-6)&(x[:,6:].sum(1)>0)
        brack=np.minimum(x[:,0],x[:,1])
        r=np.maximum(brack-1.e-6,0.)*ok
        u=np.maximum(x[:,0],x[:,1])+1.e-6
        highs.append(u[ok].min());worst.append(int(np.where(ok,u,np.inf).argmin()))
        points.append(int((r>=1).sum()))
        if r.min()<=0.:
            lows.append(0.)
        else:
            shape=ConvexHull(a*r[:,None])
            lows.append(max(0.,-shape.equations[:,3].max()))
    return dict(radial_lower=lows,radial_upper=highs,worst=worst,rays=points)
def all_results():
    d=pd.read_csv(HOLD/'conditions.csv.gz')
    records,meta=load(d)
    checks=classify(records);meta.update(checks)
    print(meta)
    refs=pd.read_csv(DIRECTORY/'finalCounts.csv')
    refs=refs.query("case=='broad' & tag=='liberal' & screen=='strict' & family=='near'").sort_values(['cell','arm'])
    ids0=records['different'][0];np.testing.assert_array_equal(ids0,records['rise'][0])
    idx=records['axial'][0];np.testing.assert_array_equal(idx,records['directions'][0])
    nominal=np.vstack([np.load(f)['capacity'] for _,f in paths_load(len(d))])
    scores=d.loc[ids0,['cell','arm','id','index','case','tag','life','tick','pose','guild','jaw','hand','challenge']].copy()
    for k in ('axial','rise'):
        for part in ('jaw','full'):
            scores[k+'_'+part]=nominal[ids0,STUDY.index(k+'_'+part),0]>1.000001
    assert scores.axial_full.sum()==len(idx)
    worst=0.
    for k in ('axial','rise','different'):
        ids,vals=records[k]
        for j,nm in enumerate(tags(k)):
            raw=vals[:,j]
            flag=(raw[:,2:5].max(1)<=1.e-6)&(raw[:,6:].sum(1)>0)
            pass0=(raw[:,0]>1.000001)&flag
            label=k+'_'+nm
            scores[label]=False
            scores.loc[ids,label]=pass0
        if k!='different':
            v=vals[:,:,0]
            worst=max(worst,(v[:,::2]-v[:,1::2]).max())
            for name in SITES[k]:
                scores[k+'_'+name+'_extra']=scores[k+'_'+name+'_full']&~scores[k+'_'+name+'_jaw']
                scores[k+'_'+name+'_beyond']=scores[k+'_'+name+'_full']&~scores[k+'_jaw']
    for side in ('jaw','full'):
        high_lists=[('five','ten'),('ten','twenty'),('hand','ten'),('tooth','ten')]
        for high,low in high_lists:
            i,j=[tags('axial').index(k+'_'+side) for k in (high,low)]
            x=records['axial'][1]
            worst=max(worst,float((x[:,j,0]-x[:,i,1]).max()))
        for k in SITES['axial']:
            assert not (scores['axial_'+k+'_'+side]&~scores['axial_'+side]).any()
    assert worst<1.e-6
    s=sphere(records['directions'][1])
    p=pd.DataFrame(s,index=idx)
    assert (p.radial_lower<=p.radial_upper+1.e-6).all()
    scores['ball_inner']=False;scores['ball_outer']=False
    scores.loc[idx,'ball_inner']=p.radial_lower>1.
    scores.loc[idx,'ball_outer']=p.radial_upper>=1.
    scores['requires_hands']=scores.axial_full&~scores.axial_jaw
    cols=list(scores.select_dtypes('bool').columns)
    gr=scores.groupby(['cell','arm'])[cols].sum().reset_index()
    table=refs[['cell','arm','id','intercept','lives','joint']].merge(gr,on=['cell','arm'],how='left',validate='one_to_one').fillna(0)
    np.testing.assert_array_equal(refs.axial_full.to_numpy(),table.axial_full.to_numpy())
    out=[]
    for g,tb in table.groupby('arm'):
        for k in cols:
            r=tb[k]/tb.intercept
            out.append(dict(arm=int(g),key=k,proposals=tb.intercept.sum(),cases=tb[k].sum(),settings=(tb[k]>0).sum(),
                fraction=r.mean(),ratio=tb[k].sum()/tb.joint.sum(),peak=r.max()))
    meta.update(subset=float(worst),n=len(scores),directions=len(axes()))
    put(STRESS/'summary.json',meta)
    result=pd.DataFrame(out);result.to_csv(STRESS/'probabilities.csv',index=False)
    table.to_csv(STRESS/'counts.csv',index=False)
    scores.join(p).to_csv(STRESS/'placements.csv.gz',index_label='condition',compression=dict(method='gzip',mtime=0))
    print(result.pivot(index='key',columns='arm',values='cases').to_string())
    print(p[['radial_lower','radial_upper','rays']].quantile([0.,.5,.9,.99,1.]).to_string())
if __name__=='__main__':all_results()
