"""Sharp replacement-age bounds with no fertility schedule, only a cap.
Standard Python 3.10+. All quantities are exact fractions of the decimal inputs.
"""
from fractions import Fraction as Q
from itertools import accumulate
from check_stationary import read
import sys

def pack(x,A):
    """First moment about the nearest age of total x packed at cap A."""
    i=x//A
    return i*x-A*i*(i+1)/2

def formula(k,L,A,G,f):
    """Allow any 0<=b_x<=A, total G, k<=x<=L, nonincreasing survival with ell_L=f.
    Empty -> None. Otherwise endpoints in years, inclusive.
    """
    A,G,f=map(Q,(A,G,f))
    if k<=0 or L<k or A<=0 or G<0 or not 0<=f<1:raise ValueError()
    n=L-k+1
    H=(1-f*G)/(1-f)
    if G>n*A or H<0 or H>min(G,(n-1)*A):return None
    g_min=k+f*pack(G,A)+(1-f)*pack(H,A)
    z=min(A,G-H);v=G-z
    g_max=L if v==0 else L-(1-f*z)*(1+pack(v,A)/v)
    return g_min,g_max
def witness(k,L,A,G,f):
    A,G,f=map(Q,(A,G,f))
    if not formula(k,L,A,G,f):return None
    n=L-k+1;H=(1-f*G)/(1-f)
    def packed(q,size):
        return [max(Q(0),min(A,q-i*A)) for i in range(size)]
    b=packed(G,n);h=packed(H,n)
    e=[f+(1-f)*p/q if q else f for p,q in zip(h,b)]
    z=min(A,G-H);v=G-z
    a=packed(v,n-1)[::-1]+[z]
    t=[(1-f*z)/v if v else f]*(n-1)+[f]
    return [(b,e),(a,t)]
def check_witness(k,L,A,G,f):
    A,G,f=map(Q,(A,G,f))
    facts=formula(k,L,A,G,f)
    if facts is not None:
        assert k<=facts[0]<=facts[1]<=L
        for g,(b,e) in zip(facts,witness(k,L,A,G,f)):
            assert len(b)==len(e)==L-k+1 and min(b)>=0 and max(b)<=A and sum(b)==G
            assert e==sorted(e,reverse=True) and e[0]<=1 and e[-1]==f
            assert sum(v*u for v,u in zip(b,e))==1
            assert sum((i+k)*v*u for i,(v,u) in enumerate(zip(b,e)))==g
    return facts

def rows(table):
    f=Q(1,1000);u=f/2
    pairs={(v['sm'],v['form']):Q(v['g']) for v in table if v['type']=='Bird'}
    out=[]
    for v in table:
        if v['model']!='GTR':continue
        L,s=int(v['end']),int(v['sm'])
        G,A,T=map(Q,(v['gross'],v['aen'],v['g']))
        for delay in ([0,1] if v['form'] in ('Weibull','hyperbolic') else [0]):
            k=s+delay
            exact=check_witness(k,L,A,G,f)
            low,high=exact if exact is not None else (None,None)
            # Lower envelope under all fieldwise half-unit perturbations.
            # It suffices to relax the two packed sums independently because
            # pack(x,A) increases in x and decreases in A.
            Hlow=max(0,(1-f*(G+u))/(1-f))
            best=k+f*pack(G-u,A+u)+(1-f)*pack(Hlow,A+u)
            no_root=(G-u)*f>1 or G-u>(L-k+1)*(A+u)
            paired=None;centroid=None;tv=None
            if v['type']=='Reptile' and v['form']!='hyperbolic' and not no_root:
                B=pairs[v['sm'],v['form']]
                paired=k+f*(G-u)*max(0,B-u-k)
                if T+u>=k:
                    centroid=max(0,(paired-(T+u))/(f*(G-u)))
                    tv=centroid/(L-k)
            out.append(dict(id=v['id'],type=v['type'],form=v['form'],s=s,k=k,delay=delay,exact_min=low,exact_max=high,
                invalid=no_root,lower_print=best,upper_printed_age=T+u,
                too_young=not no_root and best>T+u,lower_paired=paired,paired_fail=paired is not None and paired>T+u,
                required_shift=centroid,tv_lower=tv))
    return out

def show(table):
    print('row    age0   min age    max age   safe min   upper print   paired min')
    for r in rows(table):
        if r['invalid']:continue
        def fmt(key):
            x=r[key]
            return ' '*11 if x is None else f'{float(x):11.6f}'
        print(r['id'],r['k'],*(fmt(key) for key in ('exact_min','exact_max','lower_print','upper_printed_age','lower_paired')))
if __name__=='__main__':
    show(read(*sys.argv[1:]))
