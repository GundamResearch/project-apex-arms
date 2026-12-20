"""BQ10. All BQ10 confidence limits are Monte Carlo, not species intervals."""
from rival_panel import *
from scipy.stats import t as tdist
from world_score import safe
import pandas as pd
def compare(x,tests):
    # The independent clusters are adjacent world pairs even where no donor is used.
    assert x.ndim==1 and len(x)%2==0 and np.isfinite(x).all()
    u=x.reshape(-1,2).mean(1)
    m=u.mean();se=u.std(ddof=1)/np.sqrt(len(u))
    d=tdist.isf(.025/tests,len(u)-1)*se
    return dict(estimate=m,se=se,low=m-d,high=m+d,n=len(x),clusters=len(u),comparisons=tests,positive=(x>0.).mean(),negative=(x<0.).mean())
def unpack(j,config,sig):
    a=[];meta=[]
    for offset in range(0,config['n'],W):
        file=output(config,offset)
        t=get(file.with_suffix('.json'))
        assert sha(file)==t['sha'] and t['design']==sig and j==t['cell'] and t['first_key']==offset
        assert t['first']==BASE10+REGIMES.index(config['label'])*100000+offset
        with np.load(file) as g:a.append({k:g[k] for k in g if k!='census'})
        meta.append(t)
    x={k:np.concatenate([v[k] for v in a]) for k in a[0]}
    nv=x['terminal'].sum(1)
    assert x['projection'].shape==(config['n'],len(PREVIEW),len(config['tests']),2)
    assert len(x['terminal'])==config['n']
    assert (x['breeders']==x['signal'].sum(2)).all()
    assert (x['duration'].sum(1)==264).sum()==int((nv[:,0]>0).sum())
    c=x['components'].sum(1)
    err=max(np.abs(c[:,:,:5].sum(-1)-c[:,:,5]).max(),np.abs(x['end'][:,26:]-x['start'][:,26:]-c[:,:,5]).max())
    assert err<1.e-9
    d0=x['trace'][:,-1];n=d0[:,-1]
    assert np.array_equal(n,x['breeders'][:,-1])
    s=safe(d0,n[:,None])
    suc=np.column_stack([nv[:,k]>0 for k in range(4)]).astype(float)
    outcomes=dict(persist=suc[:,0],rivals=suc[:,1],small=suc[:,2],large=suc[:,3],size=nv[:,0].astype(float),
        adults=n,steps=x['duration'].sum(1),gain_shift=c[:,0,1],memory_shift=c[:,1,1],
        gain_expression=np.nan_to_num(s[:,3]),memory_expression=np.nan_to_num(s[:,4]),
        gain_response=np.nan_to_num(s[:,7]-s[:,5]),memory_response=np.nan_to_num(s[:,8]-s[:,6]),
        gain_all=x['end'][:,26],memory_all=x['end'][:,27])
    v={k:a.mean() for k,a in outcomes.items()}
    by_adult={'signal':2,'gain_base':0,'retention_base':1,'gain':3,'retention':4}
    for k,l in by_adult.items():v[k]=np.nanmean(s[:,l])
    for k,l in enumerate(['gain','memory']):
        v[l+'_extant']=x['end'][suc[:,0]>0,26+k].mean()
        for j0,q in enumerate(TXNAMES):v[l+'_'+q]=c[:,k,j0].mean()
    v['closure']=err
    counts={k:sum(i[k] for i in meta) for k in ['n','subjects','exposed','extra','swaps','base_s','elapsed']}
    counts['breeders']=np.sum([i['breeders'] for i in meta],axis=0)
    assert counts['breeders'][0]==counts['subjects']
    counts['comparison_error']=np.max([i['max_err'] for i in meta],axis=0)
    counts['rounding']=max(i['quantization'] for i in meta)
    return v,counts,outcomes,x
def assay(x,tests,tag,nc):
    f=x['projection'][...,0];pseudo=x['projection'][...,1]
    b=x['bio'];r=x['breeders'];alive=r>0
    i=tests.index(tag['policy'])
    arms=[(k,[j]) for j,k in enumerate(tests) if j!=i and not k.startswith(('world','local'))]
    for k in ['world','local']:
        ids=[j for j,l in enumerate(tests) if l.startswith(k) and i!=j]
        if ids:arms.append((k,ids))
    for name,j in arms:
        control=f[:,:,j].mean(2)
        z=f[:,:,i]-control
        smooth=pseudo[:,:,i]-pseudo[:,:,j].mean(2)
        alt=b[:,:,j].mean(2);p=b[:,:,i]
        gap=np.divide(p-alt,r[...,None],out=np.zeros_like(p),where=alive[...,None])
        for l,step in enumerate(PREVIEW+['all']):
            obj=lambda a:a[:,l] if step!='all' else a.mean(1)
            d=obj(z)
            q=obj(smooth)
            detailed=compare(d,nc)
            yield tag|dict(update=step,alternative=name,draws=len(j),regime=f.shape[0],natural=obj(f[:,:,i]).mean(),
                reference=obj(control).mean(),exact_avg=q.mean(),max_roundoff=np.abs(q-d).max(),exposed=obj(alive).mean(),
                per_alive=d.mean()/max(1.e-30,obj(alive).mean()),gain_difference=obj(gap[:,:,3]).mean(),
                memory_difference=obj(gap[:,:,4]).mean(),signal_difference=obj(gap[:,:,2]).mean())|detailed
def score(partial=False):
    p=design()
    folder=BQ10;book=folder/'plan.json';sig=sha(book)
    assert get(book)==json.loads(json.dumps(p))
    profiles=[];data=[];instant=[];trends=[];comparison=[];hist=[]
    allsets=[(j,a) for j,a in enumerate(p['cells']) if not partial or a['mode']=='reference' and a['policy']=='natural']
    nt=(len(PREVIEW)+1)*sum(11 if len(a['tests'])>2 else 1 for j,a in enumerate(p['cells']))
    nh=(len(p['cells'])-len(REGIMES)*(1+len(ROBUST)))*15
    for i,a in allsets:
        v,counts,outcomes,x=unpack(i,a,sig)
        desc={k:a[k] for k in ('label','policy','mode')}|dict(cell=i)
        data.append(desc|counts);profiles.append(desc|v)
        if a['policy']=='natural':base=outcomes
        else:
            assert len(base)==15
            for k,u in outcomes.items():
                ref=base[k][:a['n']]
                comparison.append(desc|dict(outcome=k,natural=ref.mean(),alternative=u.mean())|compare(ref-u,nh))
        instant.extend(assay(x,a['tests'],desc,nt))
        for j,age in enumerate(MEAS):
            u=x['trace'][:,j]
            v=safe(u,u[:,-1:])
            trends.append(desc|dict(update=age,average=u[:,-1].mean(),alive=(u[:,-1]>0).mean(),
                gain_slope=np.nanmean(x['slopes'][:,j,0][u[:,-1]>0]),memory_slope=np.nanmean(x['slopes'][:,j,1][u[:,-1]>0]))|
                {key:np.nanmean(v[:,k]) for k,key in enumerate(FIELDS0[:-1])})
        for j,age in enumerate(PREVIEW):
            z=x['signal'][:,j].sum(0);a0=np.dot(z,np.arange(9)*.25-1.)/z.sum()
            hist.append(desc|dict(update=age,signal_individual=a0,**{f'n{k}':int(u) for k,u in enumerate(z)}))
            if a['policy']=='natural':
                assert abs(a0-x['bio'][:,j,0,2].sum()/z.sum())<1.e-12
    b=pd.DataFrame(instant);z=pd.DataFrame(comparison)
    if not partial:assert len(b)==nt and len(z)==nh
    g='reference_' if partial else ''
    for ar,key in [(profiles,'profiles'),(trends,'trends'),(b,'assay'),(z,'historical'),(hist,'histograms')]:
        pd.DataFrame(ar).to_csv(folder/(g+key+'.csv'),index=False)
    metrics={k:sum(v[k] for v in data) for k in ['n','subjects','exposed','extra','swaps','base_s','elapsed']}
    breeders=np.sum([k['breeders'] for k in data],0)
    metrics|=dict(breeders=breeders.tolist(),iterations=metrics['n']*264,events=24*(breeders[0]+breeders[1]),
        comparison_error=np.max([v['comparison_error'] for v in data],0).tolist(),rounding=max(q['rounding'] for q in data),
        closure=max(k['closure'] for k in profiles),histories=len(profiles),instant=nt,evolution=nh)
    metrics['events']=int(metrics['events'])
    put(folder/(g+'counts.json'),metrics)
    print(metrics)
    x0=b[(b['mode']=='reference')&(b['policy']=='natural')&(b['update']==263)]
    print(x0[['label','alternative','natural','estimate','se','low','high']].round(5).to_string(index=False))
    if not partial:
        q=z[(z['mode']=='reference')&(z.outcome=='persist')]
        print(q[['label','policy','natural','alternative','estimate','se','low','high']].round(5).to_string(index=False))
if __name__=='__main__':
    import sys
    score('part' in sys.argv)
