"""AE. Empirical grouping example. This file estimates no dinosaur parameter.
Reanalyse published same-session counts as a finite descriptive record.
"""
from io_apex import *
import pandas as pd
import numpy as np
from repeated import R,fixed_limits
SEED=97530869
REPS=20000
PREY=['Daphnia','Chironomus']
FIELDS=('N','A','C','marginal_z','attack','given_attack','homogeneous','unlabelled_lo','unlabelled_hi',
        'latent_lo','latent_hi','w_a','m_a','w_b','m_b','replay_lo','replay_hi','repeat_a','repeat_b','paired_only')
def groups():
    t=pd.read_csv(RAW/'peerj-07-7881-s001.csv')
    assert sorted(t.experiment_id)==list(range(1,125)) and len(t)==124
    assert (t.number_of_Daphnia+t.number_of_Chironomus==20).all()
    assert set(t.diet_conditioning)==set(PREY)
    u=[]
    for prey in PREY:
        y=t[[prey+'_'+v for v in ('approaches','attacks','eaten')]].values
        none=t['number_of_'+prey].values==0
        np.testing.assert_array_equal(np.isnan(y),np.broadcast_to(none[:,None],y.shape))
        n,a,c=np.nan_to_num(y,nan=0.).T
        assert np.all((n>=a)&(a>=c)&(c>=0))
        # Unobserved repeats contribute [0,1]. For A=1 the B score
        # is unobserved. If N=1, neither is observed.
        first=c*np.maximum(0.,a-1)/np.maximum(1.,n-1)
        m_first=c*(n==1)
        second=c*np.maximum(0.,c-1)/np.maximum(1.,a-1)
        m_second=c*(a==1)
        keep=c*(a>=2)
        u.append(np.stack([n,a,c,first,m_first,second,m_second,keep,first*(a>=2)],axis=1))
    return t,np.stack(u,1)
def score(rows):
    n,a,c,w1,m1,w2,m2,kept,k1=np.moveaxis(rows,-1,0)
    with np.errstate(divide='ignore',invalid='ignore'):
        p=a/n;q=c/a;z=c/n
        values=[n,a,c,z,p,q,p-q,z-1,1-z,-(1-p)/(1-p+z),1-q,w1,m1,w2,m2,
            (w1-w2-m2)/c,(w1+m1-w2)/c,w1/(c-m1),w2/(c-m2),(k1-w2)/kept]
    return np.stack(values,axis=-1)
def review():
    R.mkdir(exist_ok=True)
    t,data=groups()
    obs=score(data.sum(0))
    np.testing.assert_array_equal(obs[:,:3],[[596,535,278],[220,187,137]])
    rng=np.random.default_rng(SEED)
    bins=t.groupby(['diet_conditioning','number_of_Daphnia']).indices
    assert len(bins)==14
    counts=np.zeros((REPS,124),np.int16)
    for key,j in bins.items():
        counts[:,j]=rng.multinomial(len(j),np.ones(len(j))/len(j),size=REPS)
        np.testing.assert_array_equal(counts[:,j].sum(1),len(j))
    v=score((counts@data.reshape(124,-1)).reshape(REPS,2,-1))
    assert np.isfinite(v).all()
    low,high=np.quantile(v,[.025,.975],axis=0)
    samples=pd.DataFrame([dict(prey=p,metric=k,value=obs[i,j],lo95=low[i,j],hi95=high[i,j]) for i,p in enumerate(PREY) for j,k in enumerate(FIELDS)])
    samples.to_csv(R/'session_bootstrap.csv',index=False)
    contrast=pd.DataFrame(obs,columns=FIELDS,index=pd.Index(PREY,name='prey'))
    contrast['trials_present']=[(t['number_of_'+s]>0).sum() for s in PREY]
    contrast['trials_approached']=(data[:,:,0]>0).sum(0)
    contrast['trials_caught']=(data[:,:,2]>0).sum(0)
    contrast['resamples_wholly_positive']=(v[:,:,FIELDS.index('replay_lo')]>0).sum(0)
    contrast['resamples_wholly_negative']=(v[:,:,FIELDS.index('replay_hi')]<0).sum(0)
    contrast.to_csv(R/'sessions.csv')
    out=[]
    for key,j in bins.items():
        for i,p in enumerate(PREY):
            row=score(data[j].sum(0))[i]
            if row[0]>0:out.append(dict(prey=p,diet=key[0],daphnia_number=key[1],sessions=len(j),**dict(zip(FIELDS,row))))
    dump(R/'strata.csv',out)
    put(R/'session_design.json',dict(seed=SEED,resamples=REPS,clusters=len(t),strata=len(bins),input=sha(RAW/'peerj-07-7881-s001.csv'),
        note='Timed counts. Reordered within a recorded individual by prey type, without replacement. All contrasts are unit log-odds thought experiments. No causal slope is observed.'))
    print(contrast.T.round(5))
    print(samples[samples.metric.isin(['replay_lo','replay_hi','homogeneous','paired_only'])].round(4))
if __name__=='__main__':review()
