"""CA0 — fresh material for the prespecified pooled BX extension, no overlap with BX4."""
import handling_panel as study
import handling_score as score
from handling_panel import *
from scipy.stats import t,binomtest
import sys
BASE_STUDY=study.design
def plan(g):
    v=BASE_STUDY('primary')
    if g not in ('confirmation','negative'):raise ValueError(g)
    high=g=='confirmation'
    v.update(n=8192 if high else 4096,group=g)
    v['cells']=[z for z in v['cells'] if z['scope']=='full' and (z['rom']>1.)==high]
    for j,z in enumerate(v['cells']):z['block']=101+(0 if high else 4)+j
    v['source']['claim_repeat.py']=sha(ROOT/'src'/'claim_repeat.py')
    return v
def pooled(d):
    out=[]
    for name,r in d.groupby('outcome'):
        weights=np.full(len(r),1./len(r))
        var=(r.mcse.to_numpy()*weights)**2
        se=var.sum()**.5
        df=float(sum(var)**2/np.sum(var**2/(r.n-1))) if se>0 else 10**10
        effect=r.estimate.mean()
        z=t.ppf(.975,df)*se
        row=dict(outcome=name,settings=len(r),pairs=int(r.n.sum()),treated=r.on.mean(),blocked=r.off.mean(),change=effect,
                 se=se,df=df,low=effect-z,high=effect+z)
        if name=='persistence':
            b=int(r.better.sum());w=int(r.worse.sum())
            row.update(win=b,loss=w,sign_p=binomtest(b,b+w).pvalue if b+w>0 else 1.,
                       low_over_005=effect-z>.005,excludes_zero=abs(effect)>z)
            assert abs((b-w)/r.n.sum()-effect)<1.e-12
        out.append(row)
    return pd.DataFrame(out)
def launch():
    study.design=plan;score.design=plan
    try:
        for g in ('confirmation','negative'):
            if 'score' not in sys.argv:study.run(g)
            z,r=score.analyze(g)
            y=pooled(r);y.to_csv(BURDEN/g/'pooled.csv',index=False)
            print(g,y.round(7).to_string(index=False),flush=True)
    finally:
        study.design=BASE_STUDY;score.design=BASE_STUDY
if __name__=='__main__':launch()
