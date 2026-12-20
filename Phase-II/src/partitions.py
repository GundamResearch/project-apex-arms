"""AU. Exact rank certificates and positive indistinguishable panel distributions."""
from ordered import beta,center,power
from io_apex import *
from math import factorial
from collections import defaultdict
AU=OUT/'partitions'
from fractions import Fraction as F
from math import comb,prod
def parts(n,least=2):
    if n==0:yield ();return
    for i in range(least,n+1):
        for p in parts(n-i,i):
            yield (i,*p)
def rank(cols):
    basis={}
    for a in cols:
        w=list(map(F,a))
        for i,q in basis.items():
            if w[i]!=0:w=[b-w[i]*c for b,c in zip(w,q)]
        j=next((i for i,t in enumerate(w) if t),None)
        if j is not None:basis[j]=[b/w[j] for b in w]
    return len(basis)
def mul(a,b):
    r=[F(0)]*(len(a)+len(b)-1)
    for j,w in enumerate(a):
        for k,u in enumerate(b):r[k+j]+=w*u
    return r
def combine(P,fs):
    a=[F(1)]
    for k in P:a=mul(a,fs[k])
    return a
def matrices(n,x,q):
    B=center(q)
    def single(j):
        return [comb(j,k)*B[k]*sum(comb(j-k,i)*(-x[1])**(j-k-i)*x[k+i] for i in range(j-k+1)) for k in range(j+1)]
    fs={i:single(i) for i in range(2,n+1)}
    C=[comb(n,i)*B[i] for i in range(n)]+[F(0)]
    D=[F(0)]*n+[F(1)]
    H=[combine(p,fs) for p in parts(n) if len(p)>1]
    return H,C,D,fs[n]

def support(n,d1,d2):
    x=[F(i+1,n+2) for i in range(n+1)]
    w=[(i+1)**d1*(n+1-i)**d2 for i in range(n+1)]
    return x,[F(q,sum(w)) for q in w]
def moments(x,w):
    return [sum(u*p**k for u,p in zip(w,x)) for k in range(len(x))]
def move(x,w,h):
    n=len(x)-1
    v=[u+h/prod(y-z for z in x if y!=z) for y,u in zip(x,w)]
    base=moments(x,w);base[-1]+=h
    assert moments(x,v)==base
    return v
def ranks():
    rows=[]
    for n in range(3,13):
        for name,x,y in [('beta',beta(2,5,n),beta(3,7,n)),('grid',moments(*support(n,1,4)),moments(*support(n,2,6))),
                         ('special',beta(3,5,n),beta(2,1,n))]:
            H,C,D,A=matrices(n,x,y)
            r,s,t=rank(H),rank(H+[C,D]),rank(H+[C,D,A])
            expected=min(len(H),n),min(len(H)+2,n),min(len(H)+3,n)
            if name!='special':assert (r,s,t)==expected
            rows.append(dict(n=n,family=name,generators=len(H),proper=r,known=s,unknown=t,dimension=n,generic=int((r,s,t)==expected)))
    dump(AU/'ranks.csv',rows)
def solve(cols,b):
    """Exact column elimination. Nonbasic coordinates are zero."""
    vectors={};m=len(cols)
    for i,y in enumerate(cols):
        w=list(map(F,y))+[F(i==j) for j in range(m)]
        for j,r in vectors.items():
            if w[j]:w=[v-w[j]*t for v,t in zip(w,r)]
        k=next((l for l,q in enumerate(w[:len(b)]) if q),None)
        if k is not None:vectors[k]=[v/w[k] for v in w]
    a=list(map(F,b))+[F(0)]*m
    for j,r in vectors.items():a=[u-a[j]*v for u,v in zip(a,r)]
    assert all(t==0 for t in a[:len(b)])
    z=[-q for q in a[len(b):]]
    assert [sum(v*t for v,t in zip(r,z)) for r in zip(*cols)]==b
    return z
def refinements(pattern):
    w={():F(1)}
    for n in pattern:
        q=defaultdict(F)
        for z,u in w.items():
            for k in range(n+1):
                blocks=(k,) if k else ()
                q[tuple(sorted(z+blocks+(1,)*(n-k)))]+=u*(-1)**(n-k)*comb(n,k)
        w=q
    assert sum(w.values())==0
    return w
def convolve(u,v):
    res=defaultdict(F)
    for (a,b),g in u.items():
        for (i,j),w in v.items():res[a+i,b+j]+=g*w
    return dict(res)
def count_law(n,x,y,w):
    """Direct compound multinomial distributions, without centering or matrix ranks."""
    kernels={}
    for k in range(1,n+1):
        kernels[k]={(a,b):comb(k,a)*comb(k-a,b)*power(x,k-a,a)*power(y,k-a-b,b)
                    for a in range(k+1) for b in range(k+1-a)}
    prob=defaultdict(F)
    for parts,u in w.items():
        v={(0,0):F(1)}
        for k in parts:v=convolve(v,kernels[k])
        for h,t in v.items():prob[h]+=u*t
    assert sum(prob.values())==1 and min(prob.values())>0
    return dict(prob)
def example(n):
    px,pw=support(n,1,4);qx,qw=support(n,2,6)
    x=moments(px,pw);y=moments(qx,qw)
    shapes=list(parts(n,1));pats=[p for p in parts(n) if len(p)>1]
    w={p:F(1,len(shapes)) for p in shapes}
    H,C,D,A=matrices(n,x,y)
    b=center(y)[-1];lam=w[n,]
    if n in (8,9):
        h,g,*q=solve([C,D,*H],[-v for v in A]);shift=1
    elif n>=10:
        h,g=F(1),b
        q=solve(H,[-c-d*g for c,d in zip(C,D)]);shift=0
    else:raise ValueError
    dv=defaultdict(F)
    for t,p in zip([shift,*q],[(n,),*pats]):
        for a,z in refinements(p).items():dv[a]+=z*t
    assert sum(dv.values())==0 and dv[n,]==shift
    for i in range(1,401):
        r=F(1,2**i)
        w1={p:u+r*dv[p] for p,u in w.items()}
        if any(u<w[p]/8 for p,u in w1.items()):continue
        u=w1[n,]
        da=r*h/u;db=(x[-1]*b+r*g/u)/(x[-1]+da)-b
        t=move(px,pw,da);v=move(qx,qw,db)
        if any(c<d/8 for c,d in zip(t+v,pw+qw)):continue
        break
    else:raise ValueError('small displacement not found')
    xx=moments(px,t);yy=moments(qx,v)
    assert xx[:-1]==x[:-1] and yy[:-1]==y[:-1] and (xx!=x or yy!=y)
    exact=count_law(n,x,y,w)
    check=count_law(n,xx,yy,w1)
    assert exact==check and len(exact)==(n+2)*(n+1)//2
    def fmt(z):return list(map(str,z))
    pack=dict(n=n,epsilon=str(r),p=fmt(px),q=fmt(qx),p0=fmt(pw),q0=fmt(qw),p1=fmt(t),q1=fmt(v),
      shapes=[list(a) for a in shapes],w0=fmt(w.values()),w1=fmt(w1.values()),
      dp=str(da),dq=str(db),counts=[dict(misses=a,escapes=b,captures=n-a-b,I=str(exact[a,b]),II=str(check[a,b])) for a,b in sorted(exact)])
    put(AU/f'witness_{n}.json',pack)
    return dict(n=n,patterns=len(shapes),strings=3**n,counts=len(exact),same=int(exact==check),
        lambda_0=float(w[n,]),lambda_1=float(w1[n,]),change_lambda=float(w1[n,]-w[n,]),
        min_mass=float(min(pw+qw+t+v)),min_partition=float(min(w1.values())),delta_p=float(da),delta_q=float(db),
        p_relative=float(da/x[-1]),q_relative=float(db/y[-1]),tv_patterns=float(sum(abs(w[k]-w1[k]) for k in w)/2))
if __name__=='__main__':
    AU.mkdir(exist_ok=True)
    ranks()
    z=[example(n) for n in (8,9,10)]
    dump(AU/'examples.csv',z)
    print(z)
