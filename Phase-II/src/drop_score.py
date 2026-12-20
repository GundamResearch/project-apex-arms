"""BU. World observations, marker distributions and pedigree-conditional moments."""
from drop_panel import *
from scipy.stats import t
from world_score import writegzip,safe
import pandas as pd
PRIMARY=['strong_world','near_world','strong','mind','survival']
PRIMARY_ALLOC=['plains','one','two','six']
def estimate(v,m=1):
    # One random permutation per group of six consecutive keys. The same
    # permutation is used across the six scenarios, which enter as a block.
    x=np.reshape(v,(-1,6)).mean(1)
    s=np.std(x,ddof=1)/np.sqrt(len(x));q=t.isf(.025/m,len(x)-1)
    return dict(mean=x.mean(),se=s,lower=x.mean()-q*s,upper=x.mean()+q*s,family=m,blocks=len(x))
def summaries(tag,x):
    M=x['marks']
    c={k:M[:,:,i] for i,k in enumerate(DROP_COL)}
    c['strong_world']=((c['L']>=1.25)&(c['A']>=1.20)&(c['G']>1.)).astype(float)
    c['near_world']=((c['arm']>np.log(1.1))&(c['flex']>np.log(1.1))).astype(float)
    c['short_world']=(c['L']<=.80).astype(float)
    c['mind_world']=((c['learn']>.30)&(c['retain']>.50)).astype(float)
    c['within_variance']=c['length_sq']-c['arm']**2
    n=x['squares'][:,-1,0].astype('f8')
    ok=x['terminal'][:,:,0].sum(1)>0
    q0=x['squares'][:,0,0]
    assert (n[ok]>0).all()
    s0=n>0
    for name,i in [('strong',8),('mind',9)]:
        np.testing.assert_allclose(c[name][:,0]*n,x['derived'][:,i],atol=1.e-10)
    support=[];score={};validation=[];decomp=[]
    group=[('observed',slice(0,1)),('edges',slice(1,FIXED+1)),('parents',slice(FIXED+1,DROPS))]
    for name,h in group:
        row={}
        for key,b in c.items():
            avg=b[:,h].mean(1)
            row[key]=np.where(ok,avg,0.)
            if key in ('strong','mind','near','arm','flex','learn','retain','short','region_strong','region_near','equal_region','equal_mind','strong_world','near_world','short_world','mind_world','within_variance','regional_length_variance'):
                u=avg[ok]
                support.append(tag|dict(method=name,trait=key,n=len(ok),alive=ok.sum(),all_mean=row[key].mean(),conditional=u.mean() if len(u) else np.nan,
                    conditional_sd=u.std(ddof=1) if len(u)>1 else np.nan,
                    adult_weighted=(n[ok]@u/n[ok].sum()) if len(u) else np.nan))
        row['survival']=ok.astype(float)
        if name=='observed':score.update(row)
        if name=='edges':
            for k,v in row.items():score['edges_'+k]=v;score['residual_'+k]=score[k]-v
        if name!='parents':
            for k in ('strong','mind','near'):
                score['exposed_'+name+'_'+k]=np.where(s0,c[k][:,h].mean(1),0.)
    mu,variance=conditional(x['squares'],n)
    assert (variance[s0]>0.).all()
    score['adult']=s0.astype(float)
    score['ancestor_n']=np.where(ok,x['distinct'][:,0,0],0.)
    score['concentration']=np.where(ok,q0/np.maximum(1,n*n),0.)
    score['n']=np.where(ok,n,0.)
    score['phi_variance']=np.where(ok,variance[:,0],0.)
    for a,key in enumerate(TRAITS):
        second=c['phi_'+key]
        for name,h in group[:2]:
            z=(second[s0,h]-mu[a])/np.sqrt(variance[s0,a,None])
            validation.append(tag|dict(test=key,method=name,worlds=len(z),rep=z.shape[1],expected=mu[a],
               sample=second[s0,h].mean() if len(z) else np.nan,variance=variance[s0,a].mean() if len(z) else np.nan,
               sum_z=z.sum()/z.shape[1],sum_v=(z*z).sum()/z.shape[1],sum_phenotype=second[s0,h].sum()/z.shape[1]))
            for mark,fun in [('z',lambda u:u),('z2',np.square)]:
                y=np.zeros(len(n));y[s0]=fun(z).mean(1)
                score[mark+'_'+name+'_'+key]=y
        if a in (0,1,4,5):
            for i,when in enumerate(['first','spread','middle','late','last']):
                times=[0,15,79,175,263]
                z=q=x['squares'][:,times[i],a]
                decomp.append(tag|dict(trait=key,step=times[i],n=s0.sum(),root_count=x['distinct'][s0,times[i],a].mean() if s0.any() else np.nan,
                     q=(z[s0]/n[s0]**2).mean() if s0.any() else np.nan,conditioned_variance=variance[s0,a].mean() if s0.any() else np.nan))
    total=x['transmission'].sum(1)
    assert abs(total[...,:5].sum(-1)-total[...,5]).max()<1.e-10
    assert abs(total[...,5]-x['endpoint']+x['initial']).max()<1.e-10
    for j in LOCI:
        for u,k in enumerate(TXNAMES):score[AG[j]+'_'+k]=total[:,j,u]
    return score,support,validation,decomp
def grade():
    f=BU/'plan.json';sig=sha(f);p=get(f)
    assert p==json.loads(json.dumps(plan_bu()))
    summaries0=[];res=[];drop=[];cohort=[];metadata=[];entries={}
    keys0=['marks','squares','distinct','terminal','derived','transmission','endpoint','initial']
    for i,t0 in enumerate(p['cells']):
        a=BU/f'p{i:04d}.npz';h=get(a.with_suffix('.json'))
        assert h['design']==sig and h['sha']==sha(a)
        metadata.append(h)
        r=t0['label'];tag=dict(cell=i)|r
        with np.load(a) as z:x={k:z[k] for k in keys0}
        score,c,d,e=summaries(tag,x)
        summaries0.extend(c);res.extend(d);drop.extend(e)
        entries[r['origin'],r['geo'],r['rule'],r['block']]=score
        cohort.append(tag|{k:v.mean() for k,v in score.items()})
    for name,items in [('cells',cohort),('weights',summaries0),('validation',res),('coalescence',drop)]:
        pd.DataFrame(items).to_csv(BU/(name+'.csv'),index=False)
    def array(a,geo,law,trait):return np.stack([entries[a,geo,law,i][trait] for i in range(6)])
    comparisons=[]
    for a,law in product(PATTERNS,BUC):
        for k in score:
            if k.startswith('z'):continue
            left,right=array(a,'isolated',law,k),array(a,'native',law,k)
            outcome=k[9:] if k.startswith('residual_') else k
            primary=law=='active' and a in PRIMARY_ALLOC and outcome in PRIMARY and k!='residual_survival'
            comparisons.append(dict(origin=a,law=law,outcome=k,n=NS*6,isolated=left.mean(),connected=right.mean(),
                primary=primary)|estimate((left-right).mean(0),36 if primary else 1))
    a=pd.DataFrame(comparisons)
    assert a.primary.sum()==36
    a.to_csv(BU/'contrasts.csv',index=False)
    ctest=[]
    analytical=get(BUDIR/'predictions.json')['tests']
    for law in BUC:
        ix=[w for k,w in entries.items() if k[2]==law]
        norm=np.stack([a['adult'] for a in ix]).mean(0)
        for method in ('observed','edges'):
            for k in TRAITS:
                for label,e in [('z',0.),('z2',1.)]:
                    v=np.stack([w[label+'_'+method+'_'+k] for w in ix]).mean(0)
                    ctest.append(dict(law=law,method=method,test=label,key=k,target=e,point=v.mean()/norm.mean(),
                         coverage=norm.mean())|estimate(v-e*norm,38))
            for k,key in [('strong','individual_strong'),('near','individual_two'),('mind','individual_mind')]:
                e=analytical[key]
                v=np.stack([w['exposed_'+method+'_'+k] for w in ix]).mean(0)
                ctest.append(dict(law=law,method=method,test='prevalence',key=k,target=e,point=v.mean()/norm.mean(),
                     coverage=norm.mean())|estimate(v-e*norm,38))
    v=pd.DataFrame(ctest)
    v.to_csv(BU/'checks.csv',index=False)
    stat=dict(n=sum(m['n'] for m in metadata),updates=sum(m['steps']*m['n'] for m in metadata),
       actors=np.sum([m['breeders'] for m in metadata],axis=0).tolist(),trials=sum(m['turns']*sum(m['breeders'][:2]) for m in metadata),
       markers=sum(m['markers'] for m in metadata),replay=sum(m['replayed'] for m in metadata),
       worlds_s=sum(m['world_s'] for m in metadata),tree_s=sum(m['autopsy']['tree_s'] for m in metadata),
       drop_s=sum(m['autopsy']['drop_s'] for m in metadata),err=max(max(m['autopsy']['errors']) for m in metadata),
       telescope=max(max(m['trace'].values()) for m in metadata),peak=np.max([m['max_err'] for m in metadata],0).tolist())
    put(BU/'summary.json',stat);print(stat)
    print(a.loc[a.primary & a.origin.isin(['plains','six']),['origin','outcome','isolated','connected','mean','lower','upper']].round(5).to_string(index=False))
    print(v.query("test=='prevalence'")[['law','method','key','point','target','lower','upper']].round(6).to_string(index=False))
if __name__=='__main__':grade()
