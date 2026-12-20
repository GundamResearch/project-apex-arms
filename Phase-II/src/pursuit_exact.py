"""CL3. Exact integer backward induction. Inspect EVERY choice after EVERY realized history."""
from fractions import Fraction
from itertools import product
from functools import lru_cache
from io_apex import *
from time import perf_counter
import random
D=24
FULL=tuple(range(1,16))
PRIORS=[[(0,1),(24,1)],[(6,1),(18,1)],[(0,1),(8,2),(12,3),(23,11)],[(3,17),(19,2),(20,1),(24,3)]]
def available(m):return [i for i in range(4) if m&(1<<i)]
@lru_cache(maxsize=None)
def weight(prior,left,right):return sum(m*p**left*(D-p)**right for p,m in PRIORS[prior])
def run(p,seqs):
    states=decisions=ties=temptations=0
    @lru_cache(maxsize=300000)
    def bell(seq,k,l):
        nonlocal states,decisions,ties,temptations
        t=len(seq)
        if t==0:return 0
        base=weight(p,k,l)
        if base==0:return 0
        m,rest=seq[0],seq[1:]
        left,right=weight(p,k+1,l),weight(p,k,l+1)
        assert left+right==D*base
        prob=[0,left,right,left+right]
        opts=available(m)
        pay=[]
        for action in opts:
            v=prob[action]*D**(t-1)
            if action in (0,3):v+=D*bell(rest,k,l)
            else:v+=bell(rest,k+1,l)+bell(rest,k,l+1)
            pay.append(v)
        pref=max(opts,key=lambda a:(prob[a],a!=0))
        assert pay[opts.index(pref)]==max(pay)
        assert all(x==max(pay) for x,a in zip(pay,opts) if prob[a]==prob[pref])
        if 3 in opts and (1 in opts or 2 in opts):
            temptations+=1
            ties+=int(max(x for a,x in zip(opts,pay) if a in (1,2))==max(pay))
        states+=1;decisions+=len(opts)
        return max(pay)
    n=0
    for seq in seqs:
        bell(seq,0,0)
        n+=1
    result=dict(prior=p,n=n,states=states,foregone=temptations,ties=ties,actions=decisions)
    bell.cache_clear()
    return result
def test():
    out=[]
    t=perf_counter()
    for p in range(len(PRIORS)):
        out.append(dict(mode='complete4',**run(p,product(FULL,repeat=4))))
        rnd=random.Random(41600+p)
        out.append(dict(mode='random12',**run(p,(tuple(rnd.choices(FULL,k=12)) for i in range(512)))))
    # Counterexample. Safe or diagnostic now. Only the split tomorrow.
    # Prior on always left / always right. Stakes 1 and 2.
    assert 1+2*Fraction(1,2)<Fraction(1,2)+2
    # Hidden precision test. Stakes equal. Current safe vs test. Tomorrow split but
    # lower-cost diagnostic by changing reward: outside binary setting.
    dump(OUT/'encounter'/'exact.csv',out)
    print(out,sum(i['n'] for i in out),sum(i['states'] for i in out),round(perf_counter()-t,2))
if __name__=='__main__':test()