"""AT. Recover the law of unknown contiguous segments from ordered categorical data."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb,prod
from time import perf_counter
from io_apex import *
import numpy as np,sys
AT=OUT/'ordered'
def beta(a,b,n):
    return [prod(((F(a)+j)/(a+b+j) for j in range(k)),start=F(1)) for k in range(n+1)]
def center(a):
    return [sum(comb(k,j)*(-a[1])**(k-j)*a[j] for j in range(k+1)) for k in range(len(a))]
def power(a,y,n):
    return sum((-1)**k*comb(n,k)*a[k+y] for k in range(n+1))
def ordered_law(n,p,q,weights):
    """Generate all 3**n strings directly from the hidden probabilities.
    A partition is a tuple of labels in observation order. Repeated labels
    indicate a shared draw of p and q. They need not be consecutive here.
    """
    labels=np.array(list(product(range(3),repeat=n)),dtype=np.int16)
    table={(i,j,k):power(p,j+k,i)*power(q,k,j) for i in range(n+1) for j in range(n+1-i) for k in range(n+1-i-j)}
    @lru_cache(None)
    def block(indices):
        u=labels[:,indices]
        a,b,c=[np.sum(u==k,axis=1) for k in range(3)]
        return np.array([table[x] for x in zip(a,b,c)],dtype=object)
    law=np.zeros(3**n,dtype=object)
    for assignment,w in weights.items():
        value=w
        for k in sorted(set(assignment)):
            terms=tuple(j for j,h in enumerate(assignment) if h==k)
            value=value*block(terms)
        law+=value
    assert sum(law)==1 and min(law)>=0
    return law.reshape((3,)*n)
def labels(mask,n):
    return tuple(j-(mask&((1<<j)-1)).bit_count() for j in range(n))
def lengths(mask,n):
    b=labels(mask,n)
    return [b.count(k) for k in range(b[-1]+1)]
def runs(mask,n):
    a=[(mask>>j)&1 for j in range(n-1)]
    return tuple(i for i in range(n) if (a+[0])[i]!=([0]+a)[i])
def marginal_law(x):
    t=np.asarray(x)
    exact=t.dtype==object
    s=F(1) if exact else 1.
    values={'1':[s,s,s],'R':[0,s,s],'C':[0,0,s]}
    @lru_cache(None)
    def get(code):
        # Contract the tensor using only the observed categories and indicators.
        y=t
        for key in code:
            y=np.tensordot(np.asarray(values[key]),y,axes=(0,0))
        return y.sum().item() if isinstance(y.sum(),np.generic) else y.sum()
    P=get('R');Q=get('C')/P
    values.update(A=[-P,s-P,s-P],B=[0,-Q,s-Q])
    return get,P,Q
def moebius(c,k):
    u=list(c)
    for i in range(k):
        for j in range(1<<k):
            if (j>>i)&1:u[j]-=u[j^(1<<i)]
    return u
def recover(t):
    n=t.ndim
    if n<3:raise ValueError('at least three ordered outcomes')
    get,P,Q=marginal_law(t)
    X,Y,U,V=map(get,('A1A','B1B','AAA','BAB'))
    if X<=0 or U+2*P*X<=0:raise ValueError('unsupported record or weak repeat')
    v=V/(U+2*P*X)
    if v<=0 or Y-v*X<=0:raise ValueError('unsupported record or weak variation')
    s=P**2*v*X/(Y-v*X)
    one=F(1) if t.dtype==object else 1.
    a=[one,P];b=[one,Q]
    lam=[one,one]
    for j in range(2,n+1):
        r=get('A'+'1'*(j-2)+'A')/s
        if r<=0:raise ValueError('unsupported length')
        lam.append(r);a.append(get('B'+'R'*(j-2)+'B')/(r*v))
    mu=center(a)
    zz=1<<(n-1)
    u=[0]*zz;u[0]=one
    for r in range(1,n//2+1):
        m=2*r
        f=[prod(mu[j] for j in lengths(i,m)) for i in range(1<<(m-1))]
        c=moebius(f,m-1)
        idx=sum(1<<j for j in range(0,m-1,2))
        for i in range(1,zz):
            pts=runs(i,n)
            if len(pts)!=m:continue
            value=get(''.join('A' if j in pts else '1' for j in range(n)))
            for k,dk in enumerate(c):
                if k==idx or not dk:continue
                sub=sum((1<<pts[j+1])-(1<<pts[j]) for j in range(m-1) if (k>>j)&1)
                value-=dk*u[sub]
            u[i]=value/c[idx]
    w=u.copy()
    for j in range(n-1):
        for i in range(zz):
            if not ((i>>j)&1):w[i]-=w[i+(1<<j)]
    for k in range(2,n+1):
        value=get('C'*k)
        for i,weight in enumerate(w):
            L=lengths(i,k)
            if len(L)>1:value-=weight*prod(a[j]*b[j] for j in L)
        b.append(value/(lam[k]*a[k]))
    return a,b,w,lam
def linklaw(n,key):
    # A correlated, nonstationary, strictly positive distribution over break patterns.
    w=[F(1+((27+i*61+i*i*19+key*((i^77)%17))%127)) for i in range(1<<(n-1))]
    w[0]*=4;w[-1]*=7
    return [q/sum(w) for q in w]
def maxdiff(x,y):return max(abs(float(a-b)) for a,b in zip(x,y))
def serial(n,j=0):
    t0=perf_counter()
    a,b=[beta(x,y,n) for x,y in [((2,5),(3,7)),((1,2),(6,4)),((5,3),(8,1))][j]]
    w=linklaw(n,71+j*39)
    x=ordered_law(n,a,b,{labels(i,n):v for i,v in enumerate(w)})
    p,q,v,m=recover(x)
    assert (a,b,w)==(p,q,v)
    assert m[-1]==w[-1]
    y,z,t,l=recover(x.astype(float))
    num=dict(n=n,trial=j,records=x.size,segmentations=len(w),lambda_n=float(w[-1]),P=float(a[1]),Q=float(b[1]),exact=int((a,b,w)==(p,q,v)),
        err_p=maxdiff(a,y),err_q=maxdiff(b,z),err_blocks=maxdiff(w,t),seconds=perf_counter()-t0)
    case=dict(p=a,q=b,segmentation=w,inferred_p=p,inferred_q=q,inferred_segmentation=v,survival=m)
    put(AT/f'inversion_{n}_{j}.json',{k:[str(r) for r in h] for k,h in case.items()})
    return num
def alternatives():
    i1=[beta(2,2,3)]*2
    i2=[beta(r,r,3) for r in [F(3,2),F(19,12)]]
    result=[]
    for (p,q),z,u in [(i1,F(1,4),F(3,20)),(i2,F(1,6),F(23,150))]:
        raw={(0,0,0):z,(0,0,1):u,(0,1,0):u,(1,0,0):u,(0,1,2):1-z-3*u}
        result.append(ordered_law(3,p,q,raw).ravel())
    assert np.array_equal(*result)
    dump(AT/'counterexample.csv',[dict(record=''.join(map(str,k)),I=str(p),II=str(q),value=float(p)) for k,p,q in zip(product(range(3),repeat=3),*result)])
def main():
    AT.mkdir(exist_ok=True)
    alternatives()
    rows=[]
    for n in range(3,9):
        for i in range(3 if n<=6 else 1):
            r=serial(n,i)
            print(r,flush=True);rows.append(r)
    dump(AT/'inversion.csv',rows)
if __name__=='__main__':main()
