"""BG1 summaries. Across regimes the design is descriptive. MCSE is conditional."""
from choice_grid import *
def load(n,k):
    v=[]
    for i in range(0,D,8):
        f=ASSETS/f'q{n:02d}_{k}_{i:02d}.npz';h=get(f.with_suffix('.json'))
        assert sha(f)==h['sha'] and h['replicates']==8*BATCH*PER*len(SETTINGS)
        with np.load(f) as a:v.append(a['mean'])
    return np.concatenate(v)
def run():
    report=[];rows=[];tot=[]
    for n,k in product([8,24,64],range(len(BRANCHES))):
        a=load(n,k)
        inn=a[:,:,0,:]
        for j,(l,r) in enumerate(CAND):
            active,off,shuff,free=a[:,:,1+4*j:5+4*j,:].transpose(2,0,1,3)
            start=dict(turns=n,mode=BRANCHES[k][0],policy=j,gain=l,retention=r)
            def fit(v):return v[:,:,31]
            def rate(v):return v[:,:,15]/v[:,:,0]
            def abandon(v):return 1.-v[:,:,3]/v[:,:,0]
            vals=dict(net=fit(active)-fit(inn),switch=fit(active)-fit(off),free=fit(free)-fit(inn),specific=fit(active)-fit(shuff),
               expenditure=fit(free)-fit(active),fitness=fit(active),baseline=fit(inn),
               kg=(active[:,:,6]-off[:,:,6])/n,netkg=(active[:,:,6]-inn[:,:,6])/n,
               kill=(active[:,:,5]-off[:,:,5])/n,matches=rate(active)-rate(off),
               late_gain=active[:,:,20]/active[:,:,19]-off[:,:,20]/off[:,:,19],
               early_gain=active[:,:,22]/active[:,:,21]-off[:,:,22]/off[:,:,21],
               large=active[:,:,1]/active[:,:,0]-off[:,:,1]/off[:,:,0],
               abandon=abandon(active)-abandon(off),detour=active[:,:,2]/active[:,:,0]-off[:,:,2]/off[:,:,0],
               utility=active[:,:,30]-off[:,:,30],movement=(active[:,:,7]-off[:,:,7])/n)
            q=start.copy();m={};se={}
            for tag,v in vals.items():
                x=v.mean(1);y=v.std(1,ddof=1)/np.sqrt(BATCH)
                m[tag]=x;se[tag]=y
                q.update({tag:x.mean(),tag+'_MCSE':np.sqrt(y@y)/D,tag+'_q05':np.quantile(x,.05),tag+'_q95':np.quantile(x,.95),
                         tag+'_positive':np.sum(x>0.),tag+'_clear':np.sum(x>2.365*y),tag+'_lost':np.sum(x< -2.365*y)})
            report.append(q)
            for i in range(D):
                rows.append(dict(**start,setting=i,**{u:m[u][i] for u in vals},**{u+'_MCSE':se[u][i] for u in vals}))
        for s in range(len(SETTINGS)):
            h,l,r,tag=SETTINGS[s]
            tot.append(dict(turns=n,mode=BRANCHES[k][0],policy=h,learning=l,retention=r,arm=tag,**dict(zip(STATS,a[:,:,s,:].mean((0,1))))))
    df=pd.DataFrame(report);df.to_csv(BG/'effects.csv',index=False)
    pd.DataFrame(rows).to_csv(BG/'by_setting.csv.gz',index=False,compression=dict(method='gzip',compresslevel=5,mtime=0))
    pd.DataFrame(tot).to_csv(BG/'performance.csv',index=False)
    traces=pd.DataFrame([get(f) for f in ASSETS.glob('q*.json')])
    print(traces[['replicates','decisions','runtime']].sum())
    print(df[(df.policy==0)&(df.turns==24)][['mode','net','net_MCSE','switch','specific','free','kg','matches','late_gain','net_clear','net_lost']].round(5).to_string(index=False))
if __name__=='__main__':run()