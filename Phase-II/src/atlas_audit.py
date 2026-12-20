"""Second implementation for primary directional claims. Reads original NPZ, not the compressed kit."""
from synthesis_tables import *
import sys
A=RELEASE/'directions'
def audit():
    src=PANEL/'branches';doc=get(src/'plan.json')
    names=get(A/'traits.json')['genes'];k=doc['columns'].index('focal.L')
    Q=pd.read_csv(A/'directions.csv').set_index(['cell','variable'])
    H=pd.read_csv(A/'arm_checks.csv').set_index('cell')
    T=pd.read_csv(A/'pooled.csv').set_index(['branch','variable'])
    rows=[];w=[];w2=[]
    err=0.
    def check(a,b):
        nonlocal err
        d=np.max(np.abs(a-b)/np.maximum(1.,np.abs(a)))
        err=max(err,d)
        assert d<1e-10
    def fetch(j):
        f=src/f'p{j//3:04d}.npz'
        assert sha(f)==get(f.with_suffix('.json'))['sha']
        with np.load(f) as archive:
            v=archive['adult'].reshape(3,128,-1)[j%3]
            n=archive['terminal'].reshape(3,128,8,4)[j%3,:,:,0].sum(1)
        return pd.DataFrame(v,columns=doc['columns']).div(pd.Series(v[:,0]).replace(0,np.nan),axis=0),n
    baseline=pd.read_csv(RELEASE/'observations/BK.csv.gz').query("branch=='all'").set_index(['cell','rep'])
    for j,rec in enumerate(doc['cells']):
        tag=rec['label']
        if tag['branch']!='all':continue
        b,y=fetch(j)
        for name in names+['L','G','A','kg_body','coverage']:
            v=b['focal.'+name]
            r=Q.loc[j,name]
            check(np.array([v.mean(),v.median(),v.sem()]),r[['mean','median','se']].values.astype(float))
        check(Q.loc[(j,'absolute'),'mean'],(baseline.loc[j,'absolute']/baseline.loc[j,'focal.n']).mean())
        if tag['guild']!='HR':continue
        w.append(b['focal.L'].to_numpy())
        r0=doc['cells'][j+1]
        assert r0['label']['branch']=='noarm' and rec['first']['seed']==r0['first']['seed']
        c,z=fetch(j+1)
        w2.append(c['focal.L'].to_numpy())
        u=b['focal.L']-c['focal.L']
        a,b0=w[-1],w2[-1];l,h=np.exp([-.65,.84])
        left=(np.where(np.isnan(a),l,a)-np.where(np.isnan(b0),h,b0)).mean()
        right=(np.where(np.isnan(a),h,a)-np.where(np.isnan(b0),l,b0)).mean()
        ref=H.loc[j]
        check(np.array([u.mean(),u.sem(),u.count(),u.iloc[:64].mean(),u.iloc[64:].mean(),left,right]),
            ref[['original','se','n','rep0_63','rep64_127','all_lower','all_upper']].values.astype(float))
        rows.append([((y>0)&(z>0)).sum(),((y>0)&(z==0)).sum(),((y==0)&(z>0)).sum(),((y==0)&(z==0)).sum()])
    n11,n10,n01,n00=np.sum(rows,axis=0)
    assert [n11,n10,n01,n00]==[1475,18,18,25]
    d=np.array(w)-np.array(w2)
    ms=np.nanmean(d,1);sd=np.nanstd(d,1,ddof=1)/np.sqrt(np.isfinite(d).sum(1));pooled=T.loc['noarm','L']
    check(np.array([ms.mean(),np.linalg.norm(sd)/12]),pooled[['center','se']].values.astype(float))
    assert np.all(np.nanmean(d.reshape(12,2,64),2)<0) and H.all_upper.mean()<0
    assert len(H)==12 and (H.all_upper>0).sum()==3
    assert (Q.xs('L',level=1)['mean']<1).sum()==72 and (Q.xs('L',level=1).upper5<1).sum()==38
    assert (Q.xs('learn',level=1)['mean']>.24).sum()==35
    # Reproduce hierarchical selection from arrays and compare alternative indexing / vector norms.
    s=get(A/'traits.json')
    b=Q['mean'].unstack()[names].loc[H.index]
    scale=np.subtract(s['hi'],s['lo'])
    dd=((b-b.median()).div(scale,axis=1)**2).sum(axis=1)
    assert dd.idxmin()==332
    adult=pd.read_csv(A/'pool.csv')
    for _,r in pd.read_csv(A/'examples.csv').iterrows():
        j=r.cell
        m,_=fetch(j);v=m[['focal.'+n for n in names]]
        rep=np.nanargmin(np.linalg.norm((v.to_numpy()-b.loc[j].to_numpy())/scale,axis=1))
        assert rep==r.rep
        t=adult.query('cell==@j').reset_index(drop=True)
        row=t.iloc[np.argmin(np.linalg.norm((t[names].to_numpy()-v.iloc[rep].to_numpy())/scale,axis=1))]
        assert row.region==r.region and row.slot==r.slot
        check(row[names].to_numpy('d'),r[names].to_numpy('d'))
    out=dict(arrays=84,statistics=2304,negative_blocks=int((ms<0).sum()),halves=24,matched=[int(n) for n in [n11,n10,n01,n00]],
         paired=ms.mean(),se=np.linalg.norm(sd)/12,all_equal_keys=np.nanmean(d),both_missing_independent=[H.all_lower.mean(),H.all_upper.mean()],
         maximum_scaled_error=err,choice=int(dd.idxmin()))
    print(out)
    put(A/'dual.json',out)
if __name__=='__main__':audit()