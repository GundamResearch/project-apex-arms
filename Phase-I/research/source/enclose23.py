"""Tiny integer disk arithmetic for a reproducible enclosure calculation.

Library dependencies: only the Python standard library. A disk is (x,y,e)
and denotes all complex values in the Euclidean disk of radius e/ONE about
(x+i y)/ONE. Exact quantities represented by real disks have imaginary part
zero. There is no binary floating-point operation in any acceptance test.
Use Python without -O.
"""
if not __debug__:raise SystemExit('Enable Python assertions, without -O.')
from functools import lru_cache
from math import isqrt
BITS=192
ONE=1<<BITS
Z=(0,0,0)
E=(ONE,0,0)
def ceildiv(x,y):return -((-x)//y)
def num(x):return (x*ONE,0,0)
def fraction(x,d=1):
    assert d>0 and isinstance(x,int) and isinstance(d,int)
    return (x*ONE//d,0,1)
def pair(v,d):
    assert all(isinstance(x,int) for x in v) and d>0
    return (v[0]*ONE//d,v[1]*ONE//d,2)
def add(a,b):return (a[0]+b[0],a[1]+b[1],a[2]+b[2])
def sub(a,b):return (a[0]-b[0],a[1]-b[1],a[2]+b[2])
def neg(a):return (-a[0],-a[1],a[2])
def conj(a):return (a[0],-a[1],a[2])
def re(a):return (a[0],0,a[2])
def im(a):return (a[1],0,a[2])
def times(a,k):return (a[0]*k,a[1]*k,a[2]*abs(k))
def over(a,k):
    assert k>0
    return (a[0]//k,a[1]//k,ceildiv(a[2],k)+2)
def mul(a,b):
    # |da*b0 + db*a0 + da*db| + rounding, using l1 upper bounds.
    x,y,e=a;u,v,f=b
    r=((abs(x)+abs(y))*f+(abs(u)+abs(v)+f)*e+ONE-1)>>BITS
    return ((x*u-y*v)>>BITS,(x*v+y*u)>>BITS,r+2)
def sq(a):return mul(a,a)
def norm2(a):
    x,y,e=a
    return ((x*x+y*y)>>BITS,0,((2*(abs(x)+abs(y))+e)*e>>BITS)+2)
def dot0(a,b):return re(mul(conj(a),b))
def cross0(a,b):return im(mul(conj(a),b))
def div(a,b):
    """Division by a positive real only. Bound residual of the rounded answer."""
    x,y,e=a;u,v,f=b
    assert v==0 and u>f
    i=x*ONE//u;j=y*ONE//u
    # |(x+iy)ONE - u(i+ij)| <= 2u; include both numerator & denominator radii.
    r=ceildiv(e*ONE+(abs(i)+abs(j))*f+2*u,u-f)
    return i,j,r
def root(a):
    x,y,e=a
    assert y==0 and x>=e
    lo=isqrt((x-e)*ONE)
    hi=isqrt((x+e)*ONE)+1
    m=(lo+hi)//2
    return (m,0,hi-m)
def hi(a):assert a[1]==0;return a[0]+a[2]
def lo(a):assert a[1]==0;return a[0]-a[2]
def mag(a):return isqrt(a[0]**2+a[1]**2)+1+a[2]
def maglo(a):return max(0,isqrt(a[0]**2+a[1]**2)-a[2])
def isum(v):
    x=y=r=0
    for a,b,c in v:x+=a;y+=b;r+=c
    return x,y,r
def mean0(v):return over(isum(v),len(v))
def diffmean(a,b):return sub(mean0(a),mean0(b))
def atan_inv(n):
    # Alternating series, argument 1/n in (0,1).
    q=n;t=0;y=Z
    while True:
        den=q*(2*t+1)
        if den>ONE:
            return y[0],0,y[2]+1
        y=add(y,fraction(1 if t%2==0 else -1,den))
        q*=n*n;t+=1
PI=sub(times(atan_inv(5),16),times(atan_inv(239),4))
assert 314159*ONE<lo(PI)*100000 and hi(PI)*100000<314160*ONE

@lru_cache(None)
def omega(n):
    assert n>=4 and (n&(n-1))==0
    if n==4:return (0,ONE,0)
    prev=omega(n//2)
    c=root(over(add(E,re(prev)),2))
    s=div(im(prev),times(c,2))
    return c[0],s[0],c[2]+s[2]
@lru_cache(None)
def twiddles(n):
    """Half a period, positive-exponent weights. Recursion is logarithmic."""
    if n==2:return (E,)
    prev=twiddles(n//2);w=omega(n)
    out=[Z]*(n//2)
    out[::2]=prev
    out[1::2]=[mul(t,w)for t in prev]
    return tuple(out)
@lru_cache(None)
def bitrev(n):
    if n==1:return (0,)
    a=bitrev(n//2)
    return tuple(2*i for i in a)+tuple(2*i+1 for i in a)
def evaluate(c):
    """Outward radix-2 discrete Fourier evaluation (positive exponent)."""
    n=len(c);assert (n&(n-1))==0
    a=[c[i]for i in bitrev(n)]
    h=1
    while h<n:
        W=twiddles(2*h)
        for i in range(0,n,2*h):
            for k,w in enumerate(W):
                j=i+k
                b=a[j];d=mul(w,a[j+h])
                a[j]=add(b,d);a[j+h]=sub(b,d)
        h*=2
    return a
def spectrum(v):
    n=len(v)
    w=evaluate(v)
    return [over(w[-i],n)for i in range(n)]
def coefficient_norm(a,order):
    n=len(a)
    return sum(min(i,n-i)**order*mag(x)for i,x in enumerate(a))
def lower_periodic(v,degree):
    """Everywhere lower bound using a sampled minimum and a chord remainder."""
    n=len(v);assert n>2*degree
    M2=coefficient_norm(spectrum(v),2)
    error=ceildiv(hi(PI)**2*M2,2*n*n*ONE**2)
    return min(map(lo,v))-error
def fmt(a):
    # Display only
    return a[0]/ONE if isinstance(a,tuple)else a/ONE
def self_test():
    for n in [8,32,512]:
        v=[pair([i-4,2*i],3*n)for i in range(n)]
        x=spectrum(evaluate(v))
        assert all(maglo(sub(q,t))==0 for q,t in zip(v,x))
        assert max(v[2]for v in x)<ONE//10**25
        w=omega(n)
        assert maglo(sub(norm2(w),E))==0
    assert maglo(sub(mul(div(num(3),root(num(7))),root(num(7))),num(3)))==0
    print('outward disk arithmetic and transform checks passed')
if __name__=='__main__':self_test()
