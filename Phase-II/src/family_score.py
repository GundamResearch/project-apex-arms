"""AY. Effective weights, censoring, quantiles and illustrative exact path replays."""
from families import *
from scipy.special import logsumexp
def summarize(values,cap,prob):
    active=(values[:,0]==1.)&(values[:,2]<cap)
    z=values[active];ans=dict(n=len(values),positive=int(active.sum()),limit=cap,base=prob)
    if not len(z):
        ans.update(effective=0.,max_share=np.nan,ratio=0.,estimate=0.,rel_se=np.nan,resolved=0)
        return ans
    logtotal=logsumexp(z[:,5]);p=np.exp(z[:,5]-logtotal)
    ess=1./(p@p);rel=math.sqrt(max(0.,(len(values)/ess-1.)/(len(values)-1.)))
    mean=math.exp(logtotal)/len(values)
    ans.update(estimate=mean*prob,ratio=mean,maximum_log=float(z[:,5].max()),effective=ess,max_share=p.max(),rel_se=rel,
                   resolved=int(ess>=100 and p.max()<=.02 and rel<=.15),mcse=rel*mean*prob)
    for j,key in [(1,'time'),(2,'peak'),(7,'at_end')]:
        i=np.argsort(z[:,j]);w=np.cumsum(p[i])
        for q in [.10,.50,.90]:
            ans[key+str(int(100*q))]=int(z[i[np.searchsorted(w,q)],j])
    return ans
def score():
    f=np.load(AY/'records.npz');rows=[];quarters=[];cases=[];traces={}
    for i,(name,K) in enumerate(plans()):
        path=f['data'][i];p0=case(name)[-1][1]
        seed=f['seeds'][i]
        meta=dict(case=i,route=name,K=K)
        u=path[:,0];c=dict(timeout=int((u==0.).sum()),cap_first=int((u==2.).sum()),end=int((u==1.).sum()),
                 max_log_step=path[:,6].max(),max_log_change=abs(path[:,5]).max(),updates=int(path[:,1].sum()))
        assert c['timeout']+c['cap_first']+c['end']==len(path)
        for cap in ([1000,10000,100000,1000000,10000000] if not K else [K//100,K//10,K]):
            r=summarize(path,cap,p0)
            rows.append(dict(**meta,**r,**c))
            if cap==K or (K==0 and cap==10000000):
                for l,z in enumerate(np.array_split(path,4)):
                    quarters.append(dict(**meta,quarter=l+1,**summarize(z,cap,p0)))
                if r['positive']>0:
                    k=np.where((u==1.)&(path[:,2]<cap))[0]
                    # First nearest to the two weighted medians in absolute log difference.
                    j=k[np.argmin(abs(np.log(path[k,1]/r['time50']))+abs(np.log(path[k,2]/r['peak50'])))]
                    v,t=run(name,K,seed[j:j+1],every=50)
                    assert np.array_equal(v[0],path[j])
                    traces[f'case_{i}']=t.astype(np.int32)
                    cases.append(dict(**meta,rep=j,seed=str(seed[j]),peak=path[j,2],when=path[j,3],end=path[j,1],target=path[j,10],rows=len(t),stride=50))
    a=pd.DataFrame(rows)
    a.to_csv(AY/'summary.csv',index=False);pd.DataFrame(quarters).to_csv(AY/'quarters.csv',index=False)
    np.savez_compressed(AY/'traces.npz',**traces);dump(AY/'trace_index.csv',cases)
    z=a[(a.K>0)&(a.K==a.limit)].set_index(['route','K'])
    test=z.xs(1000000,level='K').loc[['leg','low']]
    if test.resolved.min()==1:
        x=test.estimate.leg/test.estimate.low
        verdict=bool(x>100.)
    else:x=None;verdict=None
    h=pd.read_csv(AY/'direct.csv')
    u=dict(AY2=verdict,estimate_ratio=x,AY3=bool(h.z.abs().max()<5.),max_direct_z=float(h.z.abs().max()),eligible=int(z.resolved.sum()),
           frozen_max_log=float(a[a.K==0].max_log_change.max()),trace_cases=len(cases))
    put(AY/'status.json',u)
    print(u)
    print(z[['end','timeout','cap_first','estimate','ratio','effective','max_share','rel_se','resolved','time50','peak50']].round({'effective':1,'max_share':5,'rel_se':5}).to_string())
    print(a[a.K==0].pivot(index='route',columns='limit',values='ratio').round(5))
if __name__=='__main__':score()
