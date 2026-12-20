"""Ideal binary feedback. No movement after failure is simulated here."""
from fractions import Fraction as F
from verify import store
from menu import cases,certificate
from positive import ACTIONS
from itertools import product
def verify():
    q={k[0]:certificate(k) for k in cases()}
    a,b=[ACTIONS[k] for k in ('light','heavy')]
    # Two guaranteed intervals cover the entire task with the strict rule.
    assert F(a[2])==30 and F(b[3])==80 and F(a[3])>F(b[2])
    assert all(F(k[5])>=10 and F(k[4])>=F('1.025') for k in (a,b))
    assert q['three']['exact_count']==3 and q['four-primary']['exact_count']==4
    assert q['no-cue']['exact_count'] is None
    records=[]
    for escape in (F(j,20) for j in range(21)):
        for price in (F(j,100) for j in [0,1,5,10,25,50,75,100]):
            # Every covered state has at least one action that is guaranteed.
            # Bound over all binary completions of the unknown outcomes.
            outcomes=[]
            for left,right in ((1,0),(0,1),(1,1)):
                p=t=F(0)
                for first,second in [(left,right),(right,left)]:
                    p+=F(1,2)*(first+(1-first)*(1-escape)*second)
                    t+=F(1,2)*(1+(1-first)*(1-escape))
                outcomes.append((p,t,p-price*t))
            p_min=min(p for p,t,w in outcomes)
            t_max=max(t for p,t,w in outcomes)
            utility=min(w for p,t,w in outcomes)
            assert p_min==1-escape/2
            assert t_max==1+(1-escape)/2
            assert utility==p_min-price*t_max
            # At a forced ambiguity the direction chosen less often has chance <=1/2.
            # A perfect second choice can make up at most the surviving misses.
            # One attempt costs price. A second is weakly optimal if price<=1.
            value=F(1)-price-utility
            assert value==(escape+(1-escape)*price)/2
            records.append(dict(lost=str(escape),cost=str(price),success=str(p_min),
                attempts=str(t_max),minimum_net=str(utility),extra_capacity_3=str(value),
                extra_capacity_4=str(value/2)))
    store('feedback',dict(assumptions='Oracle miss, harmless reset if not lost. Conditional independent loss hazard only after a miss. Unit successful reward. No post-miss kinematics.',table=records))
    print(len(records),'idealized cost and escape settings checked.',flush=True)
if __name__=='__main__':verify()
