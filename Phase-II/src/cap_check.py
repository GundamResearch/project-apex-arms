"""BL9. Independent small-grid enumeration of survivorship vertices and LP checks."""
from io_apex import *
from itertools import product
from fractions import Fraction as Q
from scipy.optimize import linprog
import numpy as np
import capped
from collections import defaultdict
L=OUT/'life'

def fixed(b,k,f):
    n=len(b)
    lo=f*sum(b)
    if lo>1 or sum(b[:-1])+f*b[-1]<1:return None,0
    # For fixed b write the nonincreasing vector as a mixture of step curves.
    # At most two pure steps are needed at a vertex after imposing replacement.
    pts=[]
    for j in range(n):
        w=[u*(1 if i<j else f) for i,u in enumerate(b)]
        pts.append((sum(w),sum((i+k)*v for i,v in enumerate(w))))
    cand=[g for x,g in pts if x==1]
    for x,g in pts:
        for y,h in pts:
            if x<1<y:cand.append(g+(h-g)*(1-x)/(y-x))
    assert cand
    return (min(cand),max(cand)),len(cand)
def small():
    totals=dict(grids=0,valid=0,profiles=0,vertices=0,cohorts=0)
    for n in range(1,7):
        k=2;last=k+n-1
        for cap,div in [(2,3),(3,2),(2,1)]:
            A=Q(cap,div)
            for f in [Q(),Q(1,2),Q(1,3),Q(2,3)]:
                totals['grids']+=1
                got=defaultdict(list)
                for b in product([Q(i,div) for i in range(cap+1)],repeat=n):
                    G=sum(b)
                    if not G:continue
                    vals,count=fixed(b,k,f)
                    totals['profiles']+=1;totals['vertices']+=count
                    if vals:got[G].extend(vals)
                for i in range(1,n*cap+1):
                    G=Q(i,div)
                    result=capped.check_witness(k,last,A,G,f)
                    totals['cohorts']+=1
                    if result is None:
                        assert not got[G]
                    else:
                        totals['valid']+=1
                        if not got[G]:continue
                        assert min(got[G])>=result[0] and max(got[G])<=result[1]
                        # The minimizing fertility is on-grid. The extremal
                        # terminal mass might not be. Test equality when it is.
                        assert min(got[G])==result[0]
                        z=min(A,G-(1-f*G)/(1-f))
                        if (z*div).denominator==1:assert max(got[G])==result[1]
    return totals

def lp(rng):
    # Independent lower-bound relaxation. Joint b and y=ell*b with no
    # monotonicity constraint, which is tight at the lower extremum.
    hits=0;extreme=0.;bad=0
    for _ in range(512):
        k=int(rng.integers(1,24));n=int(rng.integers(2,48));last=k+n-1
        A=Q(int(rng.integers(1,322)),97);f=Q(int(rng.choice([0,1,7,59,233,601])),1024)
        G=Q(int(rng.integers(1,max(2,int(521*n*A)))),512)
        res=capped.check_witness(k,last,A,G,f)
        eye=np.eye(n)
        mat=np.vstack([np.hstack([-eye,eye]),np.hstack([float(f)*eye,-eye])])
        Y=np.r_[np.zeros(n),np.ones(n)]
        lp0=linprog(np.r_[np.zeros(n),np.arange(k,last+1)],A_ub=mat,b_ub=np.zeros(n*2),
            A_eq=np.vstack([1-Y,Y,mat[-1]]),b_eq=[float(G),1.,0.],bounds=(0,float(A)),method='highs')
        if not res:
            assert lp0.status==2
            bad+=1;continue
        assert lp0.success
        hits+=1;err=abs(lp0.fun-float(res[0]))
        extreme=max(extreme,err)
        # Independent upper bound, split at every vertex of the terminal mass.
        # Optimize the earlier fertility distribution using LP at each corner.
        zmin=max(Q(),G-(n-1)*A);zmax=min(A,(G-1)/(1-f))
        assert 0<=zmin<=zmax
        a=np.arange(k,last,dtype=float)
        tested=[]
        zvals=set([zmin,zmax]+[G-i*A for i in range(n) if zmin<G-i*A<zmax])
        for z in zvals:
            if G==z:tested.append(last);continue
            p=linprog(-a,A_eq=np.ones((1,n-1)),b_eq=[float(G-z)],bounds=(0,float(A)),method='highs')
            assert p.success
            tested.append(last*float(z*f)-p.fun*float((1-z*f)/(G-z)))
        extreme=max(extreme,abs(max(tested)-float(res[1])))
        assert extreme<1.e-8,extreme
    return dict(valid=hits,empty=bad,max_error=extreme)
def run():
    enum=small();cross=lp(np.random.default_rng(2088881))
    batch=capped.rows(capped.read(L/'extracted.csv'))
    data=[]
    for t in batch:
        v={k:float(value) if isinstance(value,Q) else value for k,value in t.items()}
        data.append(dict(v,exact_guard=str(t['lower_print']),exact_pair='' if t['lower_paired'] is None else str(t['lower_paired'])))
    dump(L/'cap.csv',data)
    meta=dict(enumeration=enum,lp=cross,rows=len(data))
    put(L/'cap.json',meta)
    print(meta)
if __name__=='__main__':run()
