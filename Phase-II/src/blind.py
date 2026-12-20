"""CJ. Settlement conditioned on an anonymous encounter record.
Signs are coded + then − everywhere; μ and V are the finite population moments.
"""
from io_apex import *
import math
from fractions import Fraction as Q
from itertools import product
import numpy as np
from numpy.polynomial.legendre import leggauss
from functools import lru_cache
CJ=OUT/'ecosystem'/'blind'
B=Q(99,100)
def posterior(z,sign):
    a=[1+sign*u for u in z];s=sum(a)
    if s==0:raise ValueError('conditioning on an impossible sign')
    return [v/s for v in a]
def exact(z,directions,H=20,b=B):
    n=len(z);m=len(directions)
    if n==0 and m:raise ValueError('no prey')
    row=[posterior(z,d) for d in directions]
    q=Q(1,H);r=1-q
    s=[math.prod((1-q*w[j] for w in row),start=Q(1)) for j in range(n)]
    fees=[]
    for t in range(m):
        x=Q(0)
        for j in range(n):
            poly=[Q(1)]
            for k,w in enumerate(row):
                if k==t:continue
                slope=-q*w[j]
                poly=[a+v*slope for a,v in zip(poly+[0],[0]+poly)]
            x+=row[t][j]*sum(p/(k+1) for k,p in enumerate(poly))
        fees.append(b*x)
    return b*H*(n-sum(s)),fees,s
def exhaust(z,directions,H=20,b=B):
    p=[posterior(z,d) for d in directions];n=len(z)
    surv=[Q(0)]*n;fees=[Q(0)]*len(p);cost=Q(0);norm=Q(0)
    for case in product(range(n),repeat=len(p)):
        w=math.prod((u[i] for u,i in zip(p,case)),start=Q(1))
        if not w:continue
        counts=[case.count(i) for i in range(n)]
        r=[(1-Q(1,H))**k for k in counts]
        norm+=w;cost+=w*b*H*(n-sum(r))
        for j in range(n):surv[j]+=w*r[j]
        for j,i in enumerate(case):fees[j]+=w*b*H*(1-r[i])/counts[i]
    assert norm==1
    return cost,fees,surv
def moment(z):
    m=sum(z)/len(z)
    return m,sum((v-m)**2 for v in z)/len(z)
def second_order(m,var,P,M,H,n):
    k=P+M
    if k<2:return Q(0)
    a=1-Q(1,n*H)
    u=1/(1+m) if P else Q(0)
    v=-1/(1-m) if M else Q(0)
    return -B*var*a**(k-2)*((P*u+M*v)**2-P*u**2-M*v**2)/(2*H*n)
def collision(d,h,mu,V,n,H):return -B*d*h*V/(H*n*(1+d*mu)*(1+h*mu))
def high_word(z):
    # Effective distribution under the exact draw(word,n) and the mid-point comparison.
    n=len(z)
    p=np.diff([(i*2**32+n-1)//n for i in range(n+1)])/2**32
    u=np.sign(z)*np.ceil(np.abs(z)*2**23-.5)/2**23
    return p,u
def error_bound(exposure,L=16):
    # Gauss rule on [0,1]. The 2L-th derivative of a product of linear factors
    # is bounded by the 2L-th power of the sum of their nonnegative slopes.
    if exposure==0.:return 0.
    return math.exp(4*math.lgamma(L+1)-math.log(2*L+1)-3*math.lgamma(2*L+1)+2*L*math.log(exposure))
@lru_cache(maxsize=64)
def nodes(steps,L):
    q,w=leggauss(L)
    t=(q[None,:]+1.+2.*np.arange(steps)[:,None])/(2*steps)
    return t.ravel(),np.tile(w/(2*steps),steps)
def anonymous(z,counts,H=20,numeric=False,L=16):
    z=np.array(z,dtype='d');n=len(z)
    counts=np.array(counts,dtype='i8');P,M=counts
    if not n and P+M:raise ValueError('empty source')
    if not n:return 0.,np.zeros(2),np.array([]),0.
    assert np.all(abs(z)<=1.) and H>=1 and P>=0 and M>=0
    weights,u=high_word(z) if numeric else (np.full(n,1./n),z)
    prob=(1.+np.array([[1.],[-1.]])*u[None,:])*weights
    norm=prob.sum(1)
    if np.any((norm==0.)&(counts>0)):raise ValueError('impossible record')
    prob/=np.where(norm>0.,norm,1.)[:,None]
    load=prob/H
    with np.errstate(divide='ignore'):
        logs=np.log1p(-load)
        logp=np.where(counts[:,None]>0,logs,0.)
    log_survival=counts@logp
    total=-float(B)*H*np.expm1(log_survival).sum()
    peak=(counts@load).max()
    pieces=max(1,math.ceil(peak/8.))
    t,w=nodes(pieces,L)
    coeff=np.zeros(2)
    for j in range(2):
        if not counts[j]:continue
        k=counts.copy();k[j]-=1
        p=np.exp(k[0]*np.log1p(-np.outer(t,load[0]))+k[1]*np.log1p(-np.outer(t,load[1])))
        coeff[j]=float(B)*((w@p)@prob[j])
    return total,coeff,np.exp(log_survival),error_bound(peak/pieces,L)
def prove():
    CJ.mkdir(exist_ok=True,parents=True)
    rows=[];largest=0.;tickets=0;identities=0
    groups=[[],[Q(0)],[Q(1)],[Q(-1),Q(1)],[Q(3,5),Q(-4,5),Q(1,10)],
            [Q(1),Q(1),Q(1),Q(-1)],[Q(-91,100),Q(-99,100),Q(-1)]]
    for z in groups:
        n=len(z)
        for H,k in product((1,3,20),range(6)):
            if k>0 and not n:continue
            A=Q(0)
            mu,V=moment(z) if n else (Q(0),Q(0))
            for P in range(k+1):
                s=[1]*P+[-1]*(k-P)
                p=math.comb(k,P)*((1+mu)/2)**P*((1-mu)/2)**(k-P)
                if not p:continue
                c,f,u=exact(z,s,H)
                assert (c,f,u)==exhaust(z,s,H)
                tickets+=n**k
                a,d,y,bound=anonymous([float(t) for t in z],[P,k-P],H)
                err=max([abs(a-float(c))]+[abs(float(x)-d[int(sign==-1)]) for x,sign in zip(f,s)]+
                        [abs(float(x)-v) for x,v in zip(u,y)])
                assert sum(f)==c and abs(a-np.dot([P,k-P],d))<1.e-13
                earnings=[Q(11+j*j+j,13) for j in range(k)]
                assert abs(float(sum(t*q for t,q in zip(earnings,f)))-sum(float(w)*d[int(s0==-1)] for w,s0 in zip(earnings,s)))<1.e-13
                base=exact([mu]*n,s,H)[0];delta=c-base
                if k==2:assert delta==collision(*s,mu,V,n,H)
                A+=p*delta
                largest=max(largest,err)
                rows.append(dict(bias=' '.join(str(x) for x in z),n=n,H=H,P=P,M=k-P,credit=str(c),uniform=str(base),delta=str(delta),error=err))
            assert A==0
            identities+=1
    dump(CJ/'exhaustive.csv',rows)
    # Rational differentiation about ε=0. Recover coefficient of order 2 from
    # the full polynomial by multiplying every affine factor as an array.
    coeffs=0
    for z in groups[1:]:
        n=len(z);mu,var=moment(z)
        if var==0:continue
        for H,k in product((1,4,20),range(2,13)):
            for P in range(k+1):
                value=Q(0)
                for v in z:
                    poly=[Q(1)]
                    for s in [1]*P+[-1]*(k-P):
                        b0=1-Q(1,H*n);b1=-s*(v-mu)/(H*n*(1+s*mu))
                        poly=[a*b0+b*b1 for a,b in zip(poly+[0],[0]+poly)]
                    value-=H*B*poly[2]
                assert value==second_order(mu,var,P,k-P,H,n)
                coeffs+=1
    assert largest<1.e-13 and error_bound(8.)<1.e-14
    return dict(examples=len(rows),allocations=tickets,closure=identities,coefficient=coeffs,roundoff=largest,integral_bound=error_bound(8.))
def challenge():
    rng=np.random.default_rng(7384136)
    err=np.zeros(6);trials=0;counter=None
    for i in range(2048):
        n=int(rng.integers(1,129));k=int(rng.integers(0,3073));P=int(rng.integers(0,k+1))
        H=int(rng.choice([1,4,8,20,50,128]))
        z=rng.uniform(-1.,1.,n)
        if i%11==3 and n>=2:z[1:]=1.
        a,d,y,v=anonymous(z,[P,k-P],H)
        a2,d2,y2,v2=anonymous(z,[P,k-P],H,L=32)
        u,p=high_word(z)
        g=abs(u@p-z.mean())
        assert g<=2**-24+n*2**-32+1.e-14
        err=np.maximum(err,[abs(a-np.dot(d,[P,k-P])),abs(a2-a),np.max(abs(d-d2)),abs(y2-y).max(),v,g])
        trials+=1
    assert err[0]<3.e-10 and err[2]<1.e-13
    # Nonanonymous counterexample. A second observation of the SAME identity
    # has repeat probability (1+E z²)/2 rather than (1+μ²)/2.
    same=[]
    for z in ([Q(0),Q(0)],[Q(1),Q(-1)]):
        m,V=moment(z)
        posterior_d=posterior(z,1)
        repeated=sum(a*(1+b)/2 for a,b in zip(posterior_d,z))
        same.append(float(repeated))
    assert same==[.5,1.]
    visible=[float((1+u)/2) for u in (Q(0),Q(1))]
    return dict(tests=trials,errors=err.tolist(),same_identity=same,visible_stratum=visible)
if __name__=='__main__':
    a=prove();print(a,flush=True)
    b=challenge();print(b,flush=True)
    put(CJ/'validation.json',a|b)
