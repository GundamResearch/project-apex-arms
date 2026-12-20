"""CT companion. Scale dependence of the aggregated introduction contrasts."""
from route_score import *
from scipy.special import expit,logit
from scipy.stats import t as student
import itertools
SCALE=CQ/CT/'scale'
SAMPLES=20000
BOOT=2031507813
FAMILY=81
def weights():
    v=np.zeros((3,2,2,2))
    for i,r,f in product(range(2),repeat=3):
        v[0,i,r,f]=(2*i-1)/4
        v[1,i,r,f]=(1 if i==f else -1)/4
        v[2,i,r,f]=(1 if i==r else -1)/4
    assert np.all(v.sum((1,2,3))==0.)
    return v.reshape(3,-1)
def transform(x,scale):
    return {'difference': lambda p: p, 'log_survival':np.log,'minus_log_loss':lambda p:-np.log1p(-p),'log_odds':logit}[scale](x)
def deriv(x,scale):
    return {'difference':lambda p:np.ones_like(p),'log_survival':lambda p:1/p,
          'minus_log_loss':lambda p:1/(1-p),'log_odds':lambda p:1/(p*(1-p))}[scale](x)
def boundaries(x,scale):
    return ((scale in ['log_survival','log_odds'] and np.any(x<=0.)) or
         (scale in ['minus_log_loss','log_odds'] and np.any(x>=1.)))
def means(d,name):
    with np.load(d/'blocks.npz') as z:
        ok=z['eligible'].copy()
        q=z['response'][:2,:,:,ok]
        m=q[...,1].mean(4).reshape(8,-1).T
        assert (m>=0).all() and (m<=1).all() and len(m)==sum(ok)
        H=z['contrasts'][:2,:, :,1]
        assert abs(((m@weights()[1:].T).T-H[:,ok].mean(2))).max()==0
    return m
def estimate(d,name):
    m=means(d,name);n=len(m);p=m.mean(0)
    w=weights()
    results=[];loo=(p*n-m)/(n-1)
    if name=='again':
        rng=np.random.Generator(np.random.Philox(BOOT))
        # Cluster bootstrap aggregated by distinct response pattern.
        vals,c=np.unique(m,axis=0,return_counts=True)
        draw=rng.multinomial(n,c/c.sum(),size=SAMPLES)
        boot=draw@vals/n
    else:boot=None
    for scale in ('difference','log_survival','minus_log_loss','log_odds'):
        if boundaries(p,scale):
            for k in ['global','match_future','match_community']:
                results.append(dict(panel=name,kind=scale,test=k,status='boundary',n=n,estimate='',se='',low='',high='',
                 jack_se='',boot_low='',boot_high='',excluded_boot=''))
            continue
        theta=w@transform(p,scale)
        influence=(m-p)*deriv(p,scale)@w.T
        assert np.max(abs(np.mean(influence,axis=0)))<1.e-12
        se=influence.std(0,ddof=1)/(n**.5)
        jack=None if boundaries(loo,scale) else (transform(loo,scale)@w.T).std(axis=0)*np.sqrt(n-1)
        f=student.isf(.025/FAMILY,n-1)
        bounds=None;miss=''
        if boot is not None:
            with np.errstate(divide='ignore',invalid='ignore'):
                bootobs=transform(boot,scale)@w.T
            good=np.isfinite(bootobs).all(1)
            miss=int((~good).sum())
            if good.any():bounds=np.quantile(bootobs[good],[.025,.975],axis=0)
        for j,key in enumerate(['global','match_future','match_community']):
            results.append(dict(panel=name,kind=scale,test=key,status='estimated',n=n,estimate=theta[j],se=se[j],
                   low=theta[j]-f*se[j],high=theta[j]+f*se[j],jack_se=jack[j] if jack is not None else '',
                   boot_low=bounds[0,j] if bounds is not None else '',boot_high=bounds[1,j] if bounds is not None else '',excluded_boot=miss))
    if boundaries(p,'log_odds'):return results,[]
    u=p.reshape(2,2,2)
    fit=expit(logit(u[0])+(logit(u[1])-logit(u[0])).mean())
    check=weights()@np.stack([u[0],fit]).ravel()
    rows=[]
    for r,f in product(range(2),repeat=2):
        a=u[0,r,f];b=u[1,r,f]
        rows.append(dict(panel=name,R=r,F=f,n=n,less=a,more=b,margin=b-a,odds=np.exp(logit(b)-logit(a)),
                      fit_more=fit[r,f],fit_margin=fit[r,f]-a,fit_match_future=check[1],fit_match_resident=check[2]))
    return results,rows
def cascade(d,name):
    plan=get(d/'plan.json');n=plan['width'];time=plan['post']
    blocks=[];details=[]
    for off in range(0,2*plan['attempts'],n):
        valid=np.load(savepath(d,off,-1),allow_pickle=False)['valid']
        for j,c in enumerate(plan['cells']):
            if c['D']==2:continue
            with np.load(savepath(d,off,j),allow_pickle=False) as p:
                z=p['count'][valid,:,0].astype('f8')
                G=p['geography'][valid].astype('f8')
                full=p['last'][valid,:,0].astype('f8')
                h=p['traits'][valid]
            li=lambda x:h[:,:,COLUMNS_CQ.index('focal.'+x)]
            g=np.concatenate((G,full[:,None,:]),axis=1)
            ticks=time+[132]
            assert np.array_equal(z[:,ticks],g.sum(2))
            nr=z.shape[0]
            for ti,t in enumerate(ticks):
                val=g[:,ti]
                keep=z[:,t]>0
                vals=dict(n=nr,here=keep.sum(),pop=val.sum(),plains=val[:,0].sum(),away=val[:,1:].sum(),
                     sites=(val>0).sum(),local=(val[:,0]>0).sum(),multisite=((val>0).sum(1)>=2).sum())
                for a in ['arrival','arm','flex','head','strong_arm','learn','retain','coverage','kg_body']:
                    vals[a]=li(a)[:,ti].sum() if ti<len(time) else np.nan
                details.append(dict(panel=name,**c,t=t,**vals))
            cut=(z>0).sum(0)
            loss=np.r_[0,-np.diff(cut)]
            for t,count in enumerate(cut):
                blocks.append(dict(panel=name,**c,t=t,n=nr,present=count,extinction=loss[t],abundance=z[:,t].sum()))
    keys=['panel','D','R','F','t']
    u=pd.DataFrame(blocks).groupby(keys).sum().reset_index()
    x=pd.DataFrame(details).groupby(keys).sum(min_count=1).reset_index()
    for v in [u,x]:
        assert v.n.nunique()==1
    x['survival']=x.here/x.n
    x['local_persistence']=x.local/x.n
    x['founders_represented']=x['pop']/x['here'].replace(0,np.nan)
    x=x.rename(columns={'founders_represented':'mean_surviving_census'})
    x['occupied_per_survivor']=x.sites/x.here.replace(0,np.nan)
    x['pooled_density']=x['pop']/x.sites.replace(0,np.nan)
    for k in ['pop','plains','away','sites','arrival','multisite','strong_arm']:x[k+'_exposure']=x[k]/x.n
    for k in ['arm','flex','head','strong_arm','learn','retain','coverage','kg_body']:x[k+'_individual']=x[k]/x['pop'].replace(0,np.nan)
    u['survival']=u.present/u.n;u['census']=u.abundance/u.n
    u['hazard']=u.extinction/(u.present+u.extinction).replace(0,np.nan)
    for k in ['pop','plains','away']:
        assert (x[k]>=0).all()
    return u,x
def run(which=None):
    SCALE.mkdir(parents=True,exist_ok=True)
    results=[];terms=[];hist=[];spatial=[]
    panels=[('CQ3',CQ/'pressure'/'routes')]+[(name,CQ/CT/name) for name,p in getplans()]
    if which:panels=[p for p in panels if p[0] in which]
    for name,f in panels:
        estimates,temp=estimate(f,name)
        results+=estimates;terms+=temp
        a,b=cascade(f,name)
        hist.append(a);spatial.append(b)
        print(name,'futures',[(r['kind'],round(r['estimate'],5) if r['status']=='estimated' else None) for r in estimates if r['test']=='match_future'],flush=True)
    if not which:
        dump(SCALE/'transforms.csv',results)
        dump(SCALE/'fit.csv',terms)
        pd.concat(hist).to_csv(SCALE/'histories.csv',index=False)
        pd.concat(spatial).to_csv(SCALE/'sites.csv',index=False)
        put(SCALE/'uncertainty.json',dict(seed=BOOT,replicates=SAMPLES,family=FAMILY,source='Philox',bootstrap='block percentile, unadjusted'))
    return pd.DataFrame(results),pd.DataFrame(terms),pd.concat(hist),pd.concat(spatial)
if __name__=='__main__':run()