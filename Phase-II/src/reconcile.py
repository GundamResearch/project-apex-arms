"""Match independently extracted APEX endpoints to completed source tables."""
from archive_evidence import *
from replay_evidence import analyze
import math
from functools import lru_cache
from scipy.stats import t
@lru_cache
def table(f):return pd.read_csv(W/(f+'.csv'))
def select(f,**keys):
    a=table(f)
    k=np.ones(len(a),'?')
    for name,val in keys.items():k&=a[name].to_numpy()==val
    assert k.sum()==1,(f,keys,k.sum())
    return a.loc[k].iloc[0]
def source(g):
    p,a,b,c=[g[k] for k in ['panel','setting','question','outcome']]
    if p=='BR':
        r=select('../../supported_years/summary',case=int(a),when='last12')
        return r.kg,r.se_kg
    if p=='BK':
        r=table('branches/cells').iloc[int(a)]
        name=dict(end='F_persist',rival_end='R_persist',small_end='S_persist',large_end='B_persist',absolute='joint_absolute_arm').get(c,c.replace('focal.','F_'))
        return r[name],r['se_'+name]
    if p.startswith('BP'):
        f={'BP8':'swept/repeat/effects','BP9':'swept/feedback/tests'}[p]
        r=select(f,id=int(a),arm=b,outcome=c,family=g['family'])
        assert r.success_a==g['first'] and r.success_b==g['second']
        assert r.win==g['positive'] and r.loss==g['negative']
        return r.delta,r.se,r.simul_t_lo,r.simul_t_hi,r.exact_lo,r.exact_hi
    if p=='CC_stress':r=select('interference/stress/contrasts',name=a,effect=b,outcome=c)
    if p=='CC_main':r=select('interference/main/pooled',panel=a,effect=b,outcome=c)
    if p in ('CH_main','CH_stress'):r=select('evasion/'+p[3:]+'/tests',name=a,contrast=b,outcome=c)
    if p=='BQ':r=select('home/portable/precision/contrasts',policy=a,contrast=b,measure=c,denominator='eligible')
    if p=='CT':r=select('exchange/circulation/deltas',panel=a,test=b,denominator=c,measure='present')
    assert r.family==g['family']
    return r.estimate,r.mcse,r.low,r.high
def run():
    values=analyze(DEST)
    rows=[];correct=[]
    for g in values:
        x=source(g)
        if len(x)==2:
            width=t.isf(.025,g['n']-1)*x[1]
            x=(*x,x[0]-width,x[0]+width)
        names=['estimate','mcse','low','high']
        if len(x)==6:names+=['exact_lo','exact_hi']
        delta={f:abs(g[f]-v) for f,v in zip(names,x)}
        inc=max(delta.values())
        assert all(math.isfinite(v) and v<5e-9 for v in delta.values()),(g,x,delta)
        rows.append(dict(panel=g['panel'],setting=g['setting'],question=g['question'],outcome=g['outcome'],**delta))
        correct.append(g|dict(zip(names,x)))
    pd.DataFrame(rows).to_csv(DEST/'differences.csv',index=False)
    pd.DataFrame(correct).to_csv(DEST/'estimates.csv',index=False)
    put(DEST/'reference.json',correct)
    a=pd.DataFrame(rows).groupby('panel')
    z=a[['estimate','mcse','low','high','exact_lo','exact_hi']].max();z['comparisons']=a.size();print(z.to_string())
    for h in sorted(DEST.glob('provenance*.csv')):print(h.name,len(readcsv0(h)))
    dump(DEST/'checksums.csv',[dict(path=f.name,sha256=sha(f)) for f in sorted(DEST.iterdir()) if f.name!='checksums.csv' and f.is_file()])
def readcsv0(f):return pd.read_csv(f)
if __name__=='__main__':run()
