"""BB3. Withhold whole geographic cells, publication records, or ages."""
from palaeo import E,np,pd
from scipy.special import expit
from scipy.stats import spearmanr,rankdata
from scipy.optimize import minimize
def predict(X,y,tr,te):
    a=X[tr];lo=a.mean(0);sc=a.std(0)
    Z=(X-lo)/np.maximum(sc,1.e-8)
    x=np.column_stack([np.ones(X.shape[0]),Z])
    t=x[tr];b=y[tr]
    assert np.isfinite(x[tr]).all() and np.isfinite(x[te]).all() and 0<b.mean()<1
    def loss(w):
        z=t@w
        f=np.logaddexp(0,z)-b*z
        return f.sum()+.5*(w[1:]@w[1:]),t.T@(expit(z)-b)+np.r_[0.,w[1:]]
    v=minimize(loss,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options=dict(ftol=1e-12,gtol=2.e-7,maxiter=500))
    if not v.success:raise ValueError(str(v))
    return expit(x[te]@v.x)
def auc(a,p,w):
    v=a[w];s=p[w];n=np.sum(v);m=len(v)-n
    if min(n,m)==0:return np.nan
    assert np.all((v==0)|(v==1))
    return (rankdata(s)[v==1].sum()-n*(n+1)/2)/(n*m)
def clean(d):
    q=d[d.flag=='ok'].copy()
    q['log_p']=np.log1p(q.map_mm)
    q['log_gap']=np.log1p(q.moisture_gap)
    q['swing']=q.hot_C-q.cold_C
    return q
def features(q):
    age=q[['age']].values
    C=q[['mat_C','log_p','swing','growing','frost_months','precip_cv','log_gap','dry_months']].values
    return dict(one=None,exposure=q.climate_exposed.values,age=age,climate=C,joint=np.column_stack([C,age]))
def folds(q,scheme):
    if scheme=='younger':
        yield (q.min_age.to_numpy()>=16),(q.max_age.to_numpy()<16);return
    if scheme=='older':
        yield (q.max_age.to_numpy()<16),(q.min_age.to_numpy()>=16);return
    a=q.study.to_numpy();r=q.tile.to_numpy()
    if scheme=='both':
        for u,w in sorted(set(zip(a,r))):
            yield ((a!=u)&(r!=w)),((a==u)&(r==w))
        return
    x=a if scheme=='study' else r
    for k in np.unique(x):yield x!=k,x==k
def scores(q,tag):
    y=q.open.to_numpy()
    rows=[];rs=[]
    for split in ['study','tile','both','older','younger']:
        p=features(q)
        fold=list(folds(q,split))
        for name,X in p.items():
            a=np.full(len(q),np.nan);w=np.zeros(len(q),int);auc_within=[];f=np.full(len(q),-1)
            for i,(tr,te) in enumerate(fold):
                if name=='one':a[te]=y[tr].mean()
                elif name=='exposure':a[te]=X[te]
                else:a[te]=predict(X,y,tr,te)
                w[te]+=1;f[te]=i
                auc_within.append(auc(y,a,te))
            assert w.max()==1
            v=w>0
            B=(y-a)**2;R=pd.DataFrame(dict(id=q.id,split=split,sample=tag,model=name,group=f,study=q.study,open=y,p=a,brier=B))
            data=R[v];rs.append(data)
            h=np.array(auc_within);z=np.isfinite(h)
            rows.append(dict(sample=tag,split=split,model=name,n=v.sum(),blocks=len(fold),prevalence=y[v].mean(),auc=auc(y,a,v),brier=B[v].mean(),
                        study_brier=data.groupby('study').brier.mean().mean(),mixed_folds=z.sum(),auc_within=h[z].mean() if z.any() else np.nan))
    return pd.DataFrame(rows),pd.concat(rs)
def cross(q):
    q=q.query('src in ("veg","grass")').copy()
    test=(q.src=='grass').to_numpy()
    shared=set(q.family[test]) & set(q.family[~test])
    train=(~test)&~q.family.isin(shared).to_numpy()
    y=q.open.to_numpy()
    target=q.pct_open.to_numpy()
    rows=[];data=[]
    for name,x in features(q).items():
        if name=='one':continue
        a=np.full(len(q),np.nan)
        if name=='exposure':a[test]=x[test]
        else:a[test]=predict(x,y,train,test)
        c=q[test][['id','family','study','pct_open','age']].copy();c['score']=a[test];c['model']=name;data.append(c)
        for k in ['all',*sorted(q.study[test].unique())]:
            ok=test if k=='all' else test&(q.study==k).to_numpy()
            t=target[ok];u=a[ok];z=q.age.to_numpy()[ok]
            def adj(w):
                A=np.column_stack([np.ones(len(w)),rankdata(z)])
                return rankdata(w)-A@np.linalg.lstsq(A,rankdata(w),rcond=None)[0]
            ta,ua=adj(t),adj(u)
            def cor(v,w):
                return np.corrcoef(v,w)[0,1] if v.std()>1e-7 and w.std()>1e-7 else np.nan
            rows.append(dict(train=train.sum(),excluded=','.join(sorted(shared)),group=k,n=ok.sum(),model=name,rho=cor(rankdata(t),rankdata(u)),partial=cor(ta,ua)))
    return pd.DataFrame(rows),pd.concat(data)
def run():
    q=clean(pd.read_csv(E/'sites.csv'));v=q.query('src=="veg"').copy()
    v.groupby(['study','family']).open.agg(['mean','count','sum']).to_csv(E/'prevalence.csv')
    pooled=v.drop_duplicates(['x','y','age'])
    # Conflicting target or publication labels cannot be pooled with a single held-out group.
    f=v.groupby(['x','y','age'])
    A=f.open.transform('nunique');B=f.study.transform('nunique')
    pooled=v[(A==1)&(B==1)].drop_duplicates(['x','y','age'])
    print('pooled',len(pooled),'conflict',(A>1).sum(),(B>1).sum())
    a,b=scores(v,'all');c,d=scores(pooled,'pooled')
    pd.concat([a,c]).to_csv(E/'open_scores.csv',index=False)
    pd.concat([b,d]).to_csv(E/'open_predictions.csv',index=False)
    m,n=cross(q)
    m.to_csv(E/'grass_scores.csv',index=False);n.to_csv(E/'grass_predictions.csv',index=False)
    print(a.pivot(index='split',columns='model',values=['auc','brier']).round(3).to_string())
    print(m.query('model=="climate" or group=="all"').round(3).to_string(index=False))
if __name__=='__main__':run()