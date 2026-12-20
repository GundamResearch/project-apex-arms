"""BU. Finite lattice law for a reflected increment and coalescent moments.

The sums use the model as an arithmetic law. FP64 evaluation of that law
is validated separately including a rounded threshold displacement check.
"""
from community import genes,AG
from io_apex import *
from fractions import Fraction as F
from functools import lru_cache
import math,numpy as np,mpmath as mp
BUDIR=OUT/'ecosystem'/'worlds'/'pedigrees'
LOCI=(3,4,5,6,19,20,21,24)
TRAITS=[AG[j] for j in LOCI]
BASE=genes('all',True,True,None)[0,np.array(LOCI)]
WORD=65536
SCALE=float('.00003737624729588589')
PERIOD=2**26
BANDS=1024
# Each triangular deviate uses the difference of two 16-bit words.
def frequency(number,step):
    s=number*step*.5
    return np.square(np.sinc(WORD*s)/np.sinc(s))
def recursion(depth=263,recipe=BASE,initial=1.,mutation=1.):
    x,left,right,step=recipe.T
    f=(x-left)/(right-left);sd=SCALE*step/(right-left)
    k=np.arange(depth+1)[:,None]
    v1=frequency(1,sd*mutation);v2=frequency(2,sd*mutation)
    e1=-np.cos(np.pi*f)*frequency(1,sd*initial)*v1**k
    e2=.5*(1.+np.cos(2*np.pi*f)*frequency(2,sd*initial)*v2**k)
    # e2[k] minus the expected squared conditional mean at this branching point.
    d=np.concatenate([e2[:1]-e1[:1]**2,e2[1:]-v1**2*e2[:-1]],axis=0)
    w=d*(v1**(2*(depth-k)))
    np.testing.assert_allclose(w.sum(0),e2[-1]-e1[-1]**2,atol=2.e-14,rtol=1.e-13)
    return e1[-1],w
def conditional(squares,n,depth=263):
    """squares[w,t,i] sums squared descendants. No survival flag is applied."""
    mu,w=recursion(depth)
    v=np.einsum('ntg,tg->ng',squares,w)
    return mu,v/np.maximum(n[:,None].astype('f8')**2,1.)
def brute_mass(depth=3,word=16):
    a=np.array([1.])
    for _ in range(depth):a=np.convolve(a,np.r_[1:word+1,word-1:0:-1].astype('f8')/word**2)
    return a
def fractions(a):return [F.from_float(float(t)) for t in a]
def intervals(coordinates,threshold,draws=264):
    v,a,b,sd=fractions(coordinates)
    t=F.from_float(float(threshold))
    assert a<t<b
    lo=F.from_float(SCALE)*sd
    bound=draws*(WORD-1)
    u=(v-a)/lo;span=(b-a)/lo;length=(t-a)/lo
    # Each of the 2span-periodic preimages of (threshold, max] is OPEN at both ends.
    records=[];closest=1.e5
    for k in range(math.floor((u-bound)/(2*span))-1,math.ceil((u+bound)/(2*span))+1):
        lower=length+2*k*span-u;upper=(2*k+2)*span-length-u
        l=max(-bound,math.floor(lower)+1);r=min(bound,math.ceil(upper)-1)
        if l<=r:
            records.append((l,r))
            for h in (lower,upper):
                if abs(h)<bound:closest=min(closest,float(abs(h-round(h))*lo))
    return records,closest
@lru_cache(maxsize=8)
def coeff(draws,prec,word,period,bands):
    with mp.workdps(prec):
        return [(mp.sinpi(mp.mpf(k*word)/period)/(word*mp.sinpi(mp.mpf(k)/period)))**(2*draws)
                /mp.sinpi(mp.mpf(k)/period) for k in range(1,bands)]
def mass(records,draws,prec=55,word=WORD,period=PERIOD,bands=BANDS):
    assert period>draws*2*(word-1) and period//2>=bands
    with mp.workdps(prec):
        # Truncated DFT of a sum of integer triangular draws. For integer z,
        # 2 cos(pi*k*(l+r)/P) sin(pi*k*(r-l+1)/P) telescopes to two endpoint terms.
        v=coeff(draws,prec,word,period,bands)
        y=mp.mpf(0)
        for l,r in records:
            y+=r-l+1
            y+=mp.fsum(ck*(mp.sinpi(mp.mpf(k*(2*r+1))/period)-mp.sinpi(mp.mpf(k*(2*l-1))/period))
                       for k,ck in enumerate(v,1))
        area=sum(r-l+1 for l,r in records)
        bound=mp.mpf(area)*(word*mp.sinpi(mp.mpf(bands)/period))**(-2*draws)
        return y/period,bound
def direct_example():
    # Exhaustive small-lattice distribution vs paired Fourier frequencies.
    a=brute_mass();r=45
    first=[(-45,-33),(-4,8),(17,41)]
    actual=sum(a[i+r:j+r+1].sum() for i,j in first)
    z,d=mass(first,3,50,16,128,64)
    assert abs(float(z)-actual)<1.e-14
    return float(abs(float(z)-actual))
def predictions():
    threshold={0:[np.log(1.25),np.log(1.10)],1:[np.log(1.20),np.log(1.10)],3:[0.],4:[.3],5:[.5]}
    result=[];compare={};tests={}
    for j,values in threshold.items():
        for index,t in enumerate(values):
            points,dist=intervals(BASE[j],t)
            a,b=mass(points,264,55)
            # The full simulator stores and operates in binary64.
            # Compare a conservative local boundary shift to the ideal target.
            c=intervals(BASE[j],t+1.e-11)[0]
            d=intervals(BASE[j],t-1.e-11)[0]
            diff=float(mass(d,264)[0]-mass(c,264)[0]) if c!=d else 0.
            result.append(dict(coordinate=TRAITS[j],threshold=float(t),frequency=mp.nstr(a,40),
               discarded_tail=mp.nstr(b,8),grid_gap=dist,threshold_check=diff,intervals=points))
            compare[j,index]=float(a)
            print(TRAITS[j],t,float(a),mp.nstr(b,3),dist,diff,flush=True)
    tests.update(individual_strong=compare[0,0]*compare[1,0]*compare[3,0],individual_mind=compare[4,0]*compare[5,0],
       individual_two=compare[0,1]*compare[1,1])
    mu,w=recursion()
    h=dict(traits=TRAITS,recipe=BASE.tolist(),constant=SCALE,draws=264,width=WORD,period=PERIOD,bands=BANDS,
          checks=direct_example(),tests=tests,coordinates=result,cosine_mean=mu.tolist(),cosine_variance=w.sum(0).tolist())
    put(BUDIR/'predictions.json',h)
    print(tests)
if __name__=='__main__':predictions()
