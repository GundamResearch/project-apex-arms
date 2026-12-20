"""BJ. Respect initialized guild membership and terminal timing."""
from validation import *
from scipy.stats import binomtest
def load_items(tag):
    col=['pop','snapshots','focal','quality','n0','extant_t','actor_steps']
    out={c:[] for c in col}
    for i in range(0,4096,256):
        with np.load(BJ/f'{tag}_{i}.npz') as z:
            for k in col:out[k].append(z[k])
    return {k:np.concatenate(out[k],axis=int(k=='snapshots')) for k in col}
def report():
    dp=load_items('dp')
    records=[]
    for tag in ['sp','rep']:
        v=load_items(tag)
        for j,name in enumerate(GUILDS):
            ids=(dp['snapshots'][0,:,:,j].sum(1)>0)
            assert np.array_equal(ids,(v['snapshots'][0,:,:,j].sum(1)>0))
            x=dp['pop'][ids,:,j].sum(1).astype(float)
            y=v['pop'][ids,:,j].sum(1).astype(float)
            a=x==0;b=y==0
            d=b.astype(int)-a
            split=(a!=b).sum()
            lo,hi=binomtest(int(split),len(d)).proportion_ci()
            stats=compare_col(tag,name,x,y)
            u=dp['snapshots'][:,ids,:,j];h=v['snapshots'][:,ids,:,j]
            mean_diff=(h.astype(float)-u.astype(float)).sum(2).mean(1)
            records.append(dict(**stats,census_matches=int((x==y).sum()),trajectory_equal=int(np.all(u==h,axis=(0,2)).sum()),
              dp_zero=a.sum(),other_zero=b.sum(),both_zero=(a&b).sum(),changed=split,mismatched_fraction=split/len(d),
              lo=lo,hi=hi,bias=d.mean(),se=d.std(ddof=1)/len(d)**.5,trajectory_max_mean_diff=max(abs(mean_diff))))
    dump(BJ/'membership.csv',records)
    print(pd.DataFrame(records)[['target','measure','n','dp_zero','other_zero','changed','lo','hi','ks','w1']].round(5).to_string(index=False))
    put(BJ/'workload.json',{key:dict(foc=int(x['actor_steps'][:,0].sum()),rival=int(x['actor_steps'][:,1].sum()),
      total=x['actor_steps'].sum(0).astype(int).tolist(),maximum=x['quality'].max(0).tolist())
      for key,x in zip(['dp','sp','rep'],[dp,load_items('sp'),load_items('rep')])})
if __name__=='__main__':report()
