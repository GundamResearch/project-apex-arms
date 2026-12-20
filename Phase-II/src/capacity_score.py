"""Read complete secondary checks and account for unresolved solutions."""
from contact_panel import *
from friction import mu_from_sine
from functools import cached_property
def load(folder=REPLAY):
    h=get(folder/'plan.json')
    assert h['labels']==labels() and h['metrics']==METRIC
    z=sha(folder/'plan.json');n=h['n']
    r=np.full((n,len(labels()),len(METRIC)),np.nan);metadata=[]
    for f in sorted(folder.glob('l*.npz')):
        hdr=get(f.with_suffix('.json'))
        assert z==hdr['design'] and hdr['sha']==sha(f)
        metadata.append(hdr)
        index=slice(hdr['offset'],hdr['offset']+hdr['count'])
        assert not np.isfinite(r[index]).any()
        with np.load(f) as a:r[index]=a['result']
    assert np.isfinite(r).all()
    return r,metadata
def validation(g,tol=1.e-6):
    r=np.max(g[:,:,2:5],axis=2)
    ok=(r<=tol)&((g[:,:,6]+g[:,:,7])>0.)
    return ok
def assess(groups,df,r,ok):
    a=r[:,:,0];b=r[:,:,1]
    rows=[]
    for group,idx in groups.items():
        if len(idx)==0:continue
        for j,test in enumerate(labels()):
            if j<8:continue
            yes=ok[idx,j]
            num=sum(yes)
            v=a[idx,j][yes]
            wt=np.maximum(0.,v)
            iswin=(wt>1.+1.e-6)
            isloss=b[idx,j][yes]<1.-1.e-6
            assert not np.any(iswin&isloss)
            ent=dict(group=group,task=test,total=len(idx),certified=int(num),inconclusive=len(idx)-sum(iswin)-sum(isloss),
                 passed=sum(iswin),failed=sum(isloss),no_balance=sum(wt<=1.e-6),positive=sum(wt>1.e-6))
            if num:
                ent.update(mean=wt.mean(),median=np.median(wt),q90=np.quantile(wt,.90),q99=np.quantile(wt,.99),maximum=wt.max())
            rows.append(ent)
    return pd.DataFrame(rows)
def groups(d):
    out={}
    for sub in ['all','strict','tight']:
        q=d if sub=='all' else d[d[sub]]
        for t,a in q.groupby(['case','tag']):out['.'.join(t)+'.'+sub]=a.index.values
        u=q[q.tag=='liberal']
        out['liberal.'+sub]=u.index.values
        for t,a in u.groupby(['case','id','arm']):out['.'.join(map(str,t))+'.'+sub]=a.index.values
    return out
def classify(g,t,ok):
    # Flag strict margin and all cases in the guard band separately.
    rec=[]
    for j,key in enumerate(labels()[:8]):
        v=g[:,j,0]
        z=1 if j>=4 else 0
        target=t[:,z]
        if j%4==0:true=np.zeros(len(g),bool)
        elif j%4==1:true=target<0
        elif j%4==2:true=np.ones(len(g),bool)
        else:true=target<1.
        sure=(v>1.e-7)&ok[:,j]
        no=(v< -1.e-7)&ok[:,j]
        bad=(sure&~true)|(no&true)
        rec.append(dict(operator=key,safe=sure.sum(),excluded=no.sum(),predicted=true.sum(),
            ambiguous=(~(sure|no)).sum(),wrong=bad.sum(),unresolved=int((~ok[:,j]).sum()),
            largest_unexpected=np.max(np.where(true,-v,v)),min=v.min(),max=v.max()))
    return pd.DataFrame(rec)
def included(t,a,b):
    m=a&b
    v=t[m]
    return dict(n=int(m.sum()),max=float(np.max(v,initial=0.)),count=int((v>1.e-6).sum()))
def run():
    d,x=database()
    with np.load(WSET/'thresholds.npz') as z:threshold=z['critical']
    t=time0=perf_counter()
    y,meta=load();ok=validation(y)
    results=classify(y,threshold,ok)
    results.to_csv(REPLAY/'classification.csv',index=False)
    print(results.round(8).to_string(index=False))
    df=assess(groups(d),d,y,ok)
    df.to_csv(REPLAY/'groups.csv',index=False)
    peaks=[]
    for j,k in enumerate(labels()):
        v=y[:,j]
        a=ok[:,j]
        peaks.append(dict(case=k,n=len(y),ok=a.sum(),almost=v[:,7].sum(),fail=(~a).sum(),
              peak=v[:,2:5].max(),primal=v[:,2].max(),dual=v[:,3].max(),gap=v[:,4].max(),
              certified=v[a,2:5].max()))
    pd.DataFrame(peaks).to_csv(REPLAY/'checks.csv',index=False)
    bad=np.argwhere(~ok)
    pd.DataFrame([dict(index=i,task=labels()[j],**dict(zip(METRIC,y[i,j]))) for i,j in bad],columns=['index','task']+METRIC).to_csv(REPLAY/'revisit.csv',index=False)
    subset={}
    for k in ('0.5','1.0','2.0'):
        for a,b in [('teeth','torque'),('torque','assisted'),('assisted','no_moment')]:
            i,j=[labels().index(v+'_'+k) for v in (a,b)]
            subset[a+' < '+b+' @ '+k]=included(y[:,i,0]-y[:,j,0],ok[:,i],ok[:,j])
    summary=dict(total=int(ok.size),passed=int(ok.sum()),problems=len(bad),threshold_mismatch=int(results.wrong.sum()),
        subset=subset,cpu_worker_seconds=sum(k['seconds'] for k in meta))
    put(REPLAY/'summary.json',summary)
    print(summary)
    print(df.query("group=='liberal.all'")[['task','certified','passed','inconclusive','positive','median','q90']].round(5).to_string(index=False))
if __name__=='__main__':run()
