"""CS1. Invert scalar torque thresholds and show explicit model substitutions for BHI 3033."""
from force_share import *
from io_apex import RAW,INPUT,OUT,put,readcsv
import itertools,math
def transfer(path,alternatives,d):
    settings=[]
    raw=profiles(path,'published')['BHI 3033']
    spans=[('anterior',Q('130')),('posterior',Q('67')),('posterior',Q('70.5'))]
    T=raw[0]['torque']; assert T==Q('1626208.4')
    for j in alternatives:
        for side,L in spans:
            F=Q(j[side+'_N'])
            for t in CRIT:
                for pick in ('all','unmarked','adjacent','adjacent_unmarked'):
                    keep=lambda q:('unmarked' not in pick or all(v['clear'] for v in q)) and ('adjacent' not in pick or classify(q)=='adjacent')
                    pairs=[q for q in combinations(raw,2) if keep(q)]
                    rate=lambda q:capacity(q,[25,25])
                    best=max(pairs,key=rate);p=rate(best)
                    M=F*L
                    cost=1/p*T
                    settings.append(dict(model=j['name'],mapped=side+'_N',force_N=F,lever_cm=L,torque_Ncm=M,gain=M/T,
                         pressure=t,group=pick,pairs=len(pairs),**names_of(best),baseline_MPa=p,required_Ncm=t*cost,
                         equivalent_N=t*cost/L,arm_required_cm=t*cost/F,limit_MPa=M/cost,feasible=sum(rate(q)*M>=t*T for q in pairs),
                         minimal_share_first=t*best[0]['cost'][25]*T/M,minimal_share_second=t*best[1]['cost'][25]*T/M))
    save(d/'projected.csv',settings)
    return settings
def ladder(path,d):
    # Exact response to a uniform change in effective torque or force sharing.
    rows=[];detail=[]
    for mode in SOURCES:
        sites=profiles(path,mode)
        for sample in ['all','clear','no_Q_AB','BHI3033']:
            groups=[q for a in sites.values() for q in a if sample=='all' or
               sample=='clear' and q['clear'] or sample=='no_Q_AB' and q['code'] not in ('Q','AB') or
               sample=='BHI3033' and q['specimen']=='BHI 3033']
            for t in CRIT:
                for k in [13,19,25,31,37]:
                    for n,g in enumerate(sorted(groups,key=lambda q:q['cost'][k]),1):
                        rows.append(dict(mode=mode,subset=sample,threshold=t,mm=k,rank=n,count=len(groups),lower_multiplier=t*g['cost'][k],
                            specimen=g['specimen'],site=g['label'],code=g['code']))
        for name,g in sites.items():
            for a,b in combinations(g,2):
                for t in CRIT:
                    costA=a['cost'][25]*t
                    costB=b['cost'][25]*t
                    minreq=costA+costB
                    for gain in (Q(1),Q(5,4),Q(3,2),Q(2)):
                        low=costA/gain;high=1-costB/gain
                        detail.append(dict(mode=mode,**names_of([a,b]),threshold=t,gain=gain,
                          min_first=low,max_first=high,span=max(0,high-low),optimised=int(high>=low),
                          equal_moment=int(low<=Q(1,2)<=high),
                          equal_force=int(low<=a['arm']/(a['arm']+b['arm'])<=high),lower_multiplier=minreq))
    save(d/'ladder.csv',rows);save(d/'sharing.csv',detail)
def run():
    d=OUT/'cranial'/'book'
    a=readcsv(INPUT/'cranial/alternatives.csv')
    assert [int(k['posterior_N']) for k in a]==[33123,44940,53735]
    rows=transfer(RAW/FILE,a,d)
    ladder(RAW/FILE,d)
    for v in rows:
        if v['group']=='all' and v['pressure']==65:print(v['model'],v['mapped'],v['lever_cm'],v['feasible'],float(v['limit_MPa']))
if __name__=='__main__':run()