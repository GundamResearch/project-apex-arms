"""Evaluate locked AR forecasts. Histories with censored times stay in denominators."""
from delay import *
def order_at(x,p):
    v=np.sort(np.where(x==0,np.inf,x))
    def take(j):return float(v[j]) if 0<=j<len(v) and np.isfinite(v[j]) else np.nan
    i=int(np.ceil(p*len(v)))-1
    return take(i),take(int(binom.ppf(.025,len(v),p))-1),take(int(binom.ppf(.975,len(v),p)))
def score():
    sample=pd.read_csv(DIR/'chains.csv.gz',dtype={'seed':str})
    theory=pd.read_csv(DIR/'constants.csv').set_index(['t','kind'])
    pred=pd.read_csv(DIR/'prediction.csv')
    out=[];curves=[];summary=[];timing=[]
    states=np.load(DIR/'paths.npz')
    for i,u in sample.groupby('case'):
        q=u.iloc[0]
        k,t,kk=q.kind,q.t,q.scale
        ids=dict(case=i,t=t,kind=k,scale=kk,n=len(u))
        assert len(u.rep.unique())==len(u) and u.seed.nunique()==len(u)
        par=theory.loc[(t,k)]
        z=pred[(pred.t==t)&(pred.kind==k)&(pred.scale==kk)]
        v=u.middle_time.values
        for a in z.itertuples():
            assert len(u)==a.n
            p,a0,b0=order_at(v,a.p)
            n=int(((v>0)&(v<=a.check)).sum())
            out.append(dict(**ids,p=a.p,time=a.check,risk=n/len(v),upper_n=n,dev=n/len(v)-a.p,obs=p,lo=a0,hi=b0,
                       se=np.sqrt(n*(len(v)-n)/len(v)**3),without_c=a.without_c,initial=a.initial_branch,delay=par.delay,
                       formula=exp(-kk*par.C*par.c*exp(par.lim_log*a.check)),censored=int(sum(v==0)),
                       first_flank=int(u.flank_first.sum()),lost_flank=int(sum(u.flank_time>0)),tie=int(u.tie.sum())))
        s=states[str(i)];times=states[f't{i}']
        outside=(s[:,:,0]>0)&(s[:,:,2]>0)
        assert np.array_equal(s[:,-1],u[['left','mid','right']].values)
        assert np.array_equal(outside,(u.flank_time.values[:,None]==0)|(times<u.flank_time.values[:,None]))
        last=s[:,-1]
        for j,tm in enumerate(times):
            cnt0=s[:,j,1];tot=s[:,j].sum(1)
            empty=(tot==0);absent=(cnt0==0)
            pred_p=exp(-kk*par.C*par.c*exp(par.lim_log*tm))
            cand=dict(**ids,at=tm,absent=absent.mean(),flanks=outside[:,j].mean(),any_empty=int(empty.sum()),
                      fraction=np.mean(cnt0/np.maximum(1,tot)),asymptotic=pred_p)
            for name,flag in [('lost',absent),('per_mille',cnt0*1000<tot),('percent',cnt0*100<tot),
                        ('five_percent',cnt0*20<tot),('ten_percent',cnt0*10<tot)]:
                keep=flag&outside[:,j]
                cand[name]=keep.mean();cand[name+'_n']=int(keep.sum())
            curves.append(cand)
    d=pd.DataFrame(out)
    d.to_csv(DIR/'quantiles.csv',index=False)
    c=pd.DataFrame(curves)
    c.to_csv(DIR/'curves.csv',index=False)
    m=d[d.p==.5].copy()
    m['rel']=m.obs/m.time-1.
    for (t,k),g in m.groupby(['t','kind']):
        lo,hi=g.sort_values('scale').itertuples(index=False)
        w=d[d.case==hi.case]
        timing.append(dict(t=t,kind=k,median0=lo.obs,median1=hi.obs,delta=hi.obs-lo.obs,delay=hi.delay,
              relative=(hi.obs-lo.obs)/hi.delay-1.,max_error=w.dev.abs().max(),flank=hi.first_flank,
              flank0=lo.first_flank,obs=hi.n,obs0=lo.n))
    f=pd.DataFrame(timing)
    f.to_csv(DIR/'shift.csv',index=False)
    trial=f[(f.kind=='three')&(f.t>=.05)]
    peak=c[(c.kind=='three')&(c.t==.05)&(c.scale<=1000000)&(c['at'].isin([20000,40000,60000,80000,100000,120000,140000,160000]))].copy()
    assert len(peak)==8*(len(SCAN)+1)
    for (at,g) in peak.groupby('at'):
        for name in ('lost','per_mille','percent','five_percent','ten_percent'):
            a=g.loc[g[name].idxmax()];r=g[g.scale==1000000].iloc[0]
            gap=a[name]-r[name]
            summary.append(dict(at=at,detection=name,peak_scale=a.scale,maximum=a[name],large=r[name],
                   gap=gap,peak_n=a.n,peak_success=a[name+'_n'],large_n=r.n,large_success=r[name+'_n']))
    b=pd.DataFrame(summary)
    b.to_csv(DIR/'peaks.csv',index=False)
    z=b[(b['at']==80000)&(b.detection=='lost')].iloc[0]
    ans=dict(AR1=bool(trial.max_error.max()<.1),AR2=bool(trial.relative.abs().max()<=.15),AR3=bool(z.maximum>.4 and z.gap>=.2),
        max_error_main=float(trial.max_error.max()),delta_error_main=float(trial.relative.abs().max()),lost_early=int(sample.flank_first.sum()),
        incomplete=int(sample.censored.sum()),all_gone=int((sample['mask']==0).sum()),distinct=int(sample.seed.nunique()))
    put(DIR/'status.json',ans)
    print(ans)
    print(f.round(5).to_string(index=False))
    print(m[['t','kind','scale','time','obs','lo','hi','risk','first_flank','lost_flank','censored','initial','without_c']].round(4).to_string(index=False))
    print(peak[peak['at']==80000][['scale','n','lost','percent','five_percent','flanks','absent']].sort_values('scale').round(4).to_string(index=False))
if __name__=='__main__':score()
