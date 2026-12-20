"""CP1f. Exact two-environment alpha-vector envelopes with binary observations."""
from relearn import gather,BASE,put,dump,get,sha
from optima import envelope
from fractions import Fraction as F
from itertools import product,chain
from time import perf_counter
from functools import lru_cache
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import os,math,sys
import numpy as np,pandas as pd
def hull(points):
    # Nonnegative slopes of the support function correspond to the
    # concave chain between maximum y and maximum x, including both ends.
    out=[]
    for x,y in sorted(points,reverse=True):
        if out and y<=out[-1][1]:continue
        while len(out)>1:
            p,q=out[-2];r,s=out[-1]
            if (p-r)*(y-s)<(s-q)*(r-x):break
            out.pop()
        out.append((x,y))
    return tuple(reversed(out))
def merge(L,R,a=1,b=1):
    n=len(L);m=len(R)
    i=j=0
    x,y=L[0];u,v=R[0]
    out=[(x+u,a*y+b*v)]
    while i<n-1 and j<m-1:
        X,Y=L[i+1];U,V=R[j+1]
        # Compare a*(y-Y)/(X-x) to b*(v-V)/(U-u) by integer cross products.
        p=a*(y-Y)*(U-u);q=b*(v-V)*(X-x)
        if p<=q:x=X;y=Y;i+=1
        if p>=q:u=U;v=V;j+=1
        out.append((x+u,a*y+b*v))
    if i<n-1:out.extend((X+u,a*Y+b*v) for X,Y in L[i+1:])
    if j<m-1:out.extend((x+U,a*y+b*V) for U,V in R[j+1:])
    return tuple(out)
def minkowski(chains):
    if not chains:return ((0,0),)
    w=list(chains)
    while len(w)>1:
        w.sort(key=len,reverse=True)
        w.append(merge(w.pop(),w.pop()))
    return w[0]
def reference_merge(chains):
    # Sum rightward edges in order of increasing |slope|. Coalesce parallels.
    if not chains:return ((0,0),)
    if len(chains)==1:return chains[0]
    x=y=0;edges=[]
    for L in chains:
        x+=L[0][0];y+=L[0][1]
        for (i,j),(a,b) in zip(L,L[1:]):
            edges.append((F(j-b,a-i),a-i,b-j))
    z=[(x,y)];last=None
    for k,i,j in sorted(edges):
        x+=i;y+=j
        if last==k:z[-1]=(x,y)
        else:z.append((x,y))
        last=k
    return tuple(z)
def join(a,b,v):
    if len(a)*len(b)<100:
        return hull((x+p,v*y+(5-v)*q) for x,y in a for p,q in b)
    return merge(a if v else a[-1:],b if v!=5 else b[-1:],v,5-v)
def options(j):
    x,_=gather('calibration',j,'success')
    return tuple(tuple(sorted(set(sum(1<<i for i in range(5) if x[i,c,a]) for a in range(11)))) for c in range(6))
def analyze(choices,h=24,target=(1,2,3,4,6,8,12,18,24),check=False):
    power=[6**j for j in range(h+1)]
    wide=[30**j for j in range(h+1)]
    total=0;top=0
    @lru_cache(None)
    def solve(b,n):
        nonlocal total,top
        if not n:return ((0,0),)
        if b==0:return ((0,n*wide[n-1]*sum(max(k.bit_count() for k in z) for z in choices)),)
        @lru_cache(None)
        def candidates(k):
            hit=b&k;miss=b&~k;v=k.bit_count();gx=hit.bit_count()*power[n-1];gy=v*wide[n-1]
            r=solve(hit,n-1);s=solve(miss,n-1)
            z=join(r,s,v)
            if check and len(r)*len(s)<5000:
                assert z==hull((x+p,v*y+(5-v)*q) for x,y in r for p,q in s)
            return tuple((gx+x,gy+y) for x,y in z)
        lines=[hull(chain.from_iterable(candidates(k) for k in u)) for u in choices]
        z=minkowski(lines)
        if check and math.prod(len(q) for q in lines)<=20000:
            assert z==hull((sum(x for x,y in terms),sum(y for x,y in terms)) for terms in product(*lines))
        if check:assert z==hull(z)==reference_merge(lines)
        candidates.cache_clear()
        total+=len(z);top=max(top,len(z))
        return z
    z={n:solve(31,n) for n in target}
    info=dict(states=solve.cache_info().currsize,points=total,largest=top)
    solve.cache_clear()
    return z,info
def tag(j,n):return BASE/'hull'/f'cal{n}_{j:03d}.json'
HORIZON=(1,2,3,4,6,8,12,18,24)
def measure(job):
    j,h=job;src=sha(__file_path());f=tag(j,h)
    inputs=sha(DIR_TABLE);q=options(j)
    if f.is_file():
        a=get(f);assert a['source']==src and a['inputs']==inputs
        return j,a['stats'],a['elapsed'],False
    t=perf_counter()
    x,stats=analyze(q,h,tuple(k for k in HORIZON if k<h)+(h,))
    put(f,dict(index=j,inputs=inputs,source=src,options=q,envelopes=x,stats=stats,elapsed=perf_counter()-t))
    return j,stats,perf_counter()-t,True
def __file_path():
    from pathlib import Path
    return Path(__file__)
DIR_TABLE=BASE.parent/'availability.npz'
def panel(h=24):
    t=perf_counter();tag(0,h).parent.mkdir(exist_ok=True,parents=True);fresh=0
    with ProcessPoolExecutor(max_workers=int(os.environ.get('APEX_JOBS',6))) as pool:
        fs=[pool.submit(measure,(j,h)) for j in range(165)]
        for n,f in enumerate(as_completed(fs)):
            j,r,w,z=f.result();fresh+=int(z)
            if n<3 or n%10==9 or n>161:print(n+1,j,r,round(w,3),fresh,round(perf_counter()-t,2),flush=True)
    put(BASE/f'panel_{h}.json',dict(wall=perf_counter()-t,fresh=fresh))
if __name__=='__main__':panel(int(sys.argv[1]) if len(sys.argv)>1 else 24)
