"""Age structure, stage competition and clock sensitivity. Test L."""
from staged import *
from design import envelope
D=R/'transfer'
SEED=32601047
SEED_L=[61853977+1711*v for v in range(4)]
def study():
    for L in [70,1120,4480]:
        for variant in ORDER:
            for k in ('ends','log'):
                yield Calendar(life=Life(growth=variant),duration=L,style=k),128,8
        for variant in ('A','NoXM'):
            yield Calendar('no_relief',life=Life(growth=variant,juvenile_relief=0.),duration=L),128,8
    variants=dict(early_enter=Life(entry=.10),late_enter=Life(entry=.4),
        energy50=Life(juvenile_energy=.5),allometry=Life(allometry_h=.06,allometry_z=-.04),
        short=Life(extension=5.),long=Life(extension=15.),
        early_mature=Life(maturity=.35),late_mature=Life(maturity=.80),
        growth20=Life(growth_cost=.2),growth50=Life(growth_cost=.5),
        lower_retention=Life(retention=.60),higher_retention=Life(retention=.85),
        tick25=Life(tick=2.5,retention=.75**.5),tick75=Life(tick=7.5,retention=.75**1.5),
        weak_survival=Life(elasticity=.5),strong_survival=Life(elasticity=1.6))
    for label,l in variants.items():yield Calendar(label,l),64,8
    for k in (50,250):yield Calendar(f'k{k}',scale=k),64,8
    yield Calendar('refined',shape=(33,17,17)),64,8
    for b,s in enumerate(SEED_L):
        for j,w in enumerate(envelope(3,s)):
            for key in ('ends','log'):
                yield Calendar(f'world_{b}_{j}',style=key,w=w),24,8
def score(cases):
    d=analyze(D,cases)
    v=d[d.label=='central'].pivot(index=['growth','duration'],columns='spectrum',values='gap')
    a=v.xs(4480,level='duration')
    early=v.xs(70,level='duration')
    m=d[(d.duration==1120)&(d.spectrum=='ends')&d.growth.isin(['A','NoXM'])].pivot(index='growth',columns='label',values='gap')
    u=d[d.label.str.startswith('world_')].pivot(index='label',columns='spectrum',values='gap')
    u['change']=u.ends-u.log
    u.to_csv(D/'worlds.csv')
    decisions=dict(L1=bool(a.ends.min()>.25 and early.ends.abs().max()<.10),
        L2=bool((a.ends-a.log).min()>.20),
        L3=bool((m.no_relief-m.central).mean()>.10),
        early_max=early.ends.abs().max(),long_min=a.ends.min(),minimum_reduction=(a.ends-a.log).min(),
        relief=(m.no_relief-m.central).mean(),world_mean=u.ends.mean(),world_change=u.change.mean(),
        world_signs=[int((u.ends>0).sum()),int((u.ends==0).sum()),int((u.ends<0).sum())])
    put(D/'decisions.json',decisions)
    print(v.round(4));print(decisions)
if __name__=='__main__':
    cases=list(study())
    if 'score' not in sys.argv:run(D,cases,SEED,13)
    score(cases)