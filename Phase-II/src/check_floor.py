"""Check a sufficient condition using only the Python 3 standard library.

This is arithmetic on a hypothetical sampling convention in a numerical audit.
The annual relationship and schedules come from Griebeler 2021, 2023.
The assumed marginals and order of operations are explicit, not recovered code.
"""
from math import log10,fsum
from statistics import NormalDist

def gross_lower_bound():
    annual=209.379
    births=(28-14+1)*annual
    moment=annual*.001*sum(range(14,29))
    return births*.001,moment
def floor(age,m,curve):
    a=10**(.927+.362*log10(m))
    return .001*fsum((age+i)*value for i in range(29-age)
        for x in (i/(28-age),)
        for value in [a if curve=='step' else (a*(1-(.001/a)**x) if curve=='hyperbolic' else a*(1-x))])
def proof():
    # The independent schedule choice is uniform. The two animal traits may
    # depend arbitrarily on each other. Count nothing for the fourth curve.
    normal=NormalDist()
    mass=NormalDist(7090,1985/normal.inv_cdf(.975))
    age=NormalDist(15.5,1.5/normal.inv_cdf(.975))
    records=[]
    for curve,s,k in [('step',19,1500),('hyperbolic',19,2100),('linear',16,8050)]:
        assert k>0 and 1<=s<=23
        at_cutoff=min(floor(start,k,curve) for start in range(1,s+1))
        assert at_cutoff>28
        p_m=(mass.cdf(k)-mass.cdf(0))/(1.-mass.cdf(0))
        p_s=(age.cdf(s+.5)-age.cdf(.5))/(age.cdf(23.5)-age.cdf(.5))
        records.append((curve,s,k,at_cutoff,p_s,p_m,max(0.,p_s-p_m)))
    mean=fsum(line[-1] for line in records)/4.
    assert mean>.518
    return records,mean
if __name__=='__main__':
    r,t=gross_lower_bound()
    print('Deterministic step, first reproductive age 14, terminal age 28')
    print(f'Minimum replacement sum {r:.6f}   Minimum raw first moment {t:.6f} y')
    rows,value=proof()
    print('Curve         maturity<=   Mmax>=     min raw y      P(age)       P(low M)    guaranteed')
    for law,s,m,z,p,q,b in rows:
        print(f'{law:12s} {s:7d} {m:11d} {z:14.6f} {p:12.9f} {q:12.9f} {b:12.9f}')
    print(f'Uniform choice of four curves. Guaranteed fraction above 28 y {value:.9f}')
