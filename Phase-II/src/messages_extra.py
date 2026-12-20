"""CP2e. Exact small covers using common requirements, and adaptive feasibility bounds."""
from shortcode import *
import pandas as pd
from functools import lru_cache
from collections import Counter
from math import comb
BIN=CP/'dense/availability'
def requirements(V):
    strong=[]
    for k in sorted(set(V),key=lambda x:(x.bit_count(),x)):
        if not any((k&j)==j for j in strong):strong.append(k)
    return strong
def minimal(rows,n):
    # Precompute a bit per constraint. Eliminate tests dominated by another test,
    # then prune by an exact disjoint packing of the first few smallest rows.
    req=requirements(rows)
    assert 0 not in req
    tests=[sum(1<<i for i,m in enumerate(req) if m>>j&1) for j in range(n)]
    active=undominated(tests)
    usable=[tests.index(k) for k in active]
    opts=[tuple(j for j in usable if w>>j&1) for w in req]
    rank=sorted(range(len(req)),key=lambda i:(len(opts[i]),i))
    start=(1<<len(req))-1
    optset=[sum(1<<j for j in L) for L in opts]
    @lru_cache(None)
    def search(y,h):
        if y==0:return ()
        if h<1:return None
        i0=None;b=0;count=0
        for i in rank:
            if not (y>>i&1):continue
            if i0 is None:i0=i
            u=optset[i]
            if not u&b:
                b|=u;count+=1
                if count>h:return None
        for t in sorted(opts[i0],key=lambda j:-(tests[j]&y).bit_count()):
            p=search(y&~tests[t],h-1)
            if p is not None:return (t,)+p
        return None
    for h in range(1,len(req)+1):
        u=search(start,h)
        if u is not None:
            assert len(u)==h and all(any(k>>j&1 for j in u) for k in req)
            stats=dict(cores=len(req),probes=n,essential=len(active),visited=search.cache_info().currsize)
            search.cache_clear()
            return u,stats
    raise ValueError('no cover')
def fixed(a):
    ids=range(a.n)
    rows=[]
    tests=list(a.queries)
    for i in ids:
        rows.extend(a.clone[i]^a.clone[j] for j in onebits(a.conflict[i]) if j>i)
    pairs=len(rows)
    while True:
        selected,info=minimal(rows,len(tests))
        y=sum(1<<j for j in selected)
        groups={}
        for i in ids:
            m=a.clone[i]&y
            groups[m]=groups.get(m,0)|(1<<i)
        bad=False
        for b in groups.values():
            if a.possible(b):continue
            z=b
            for i in onebits(b):
                if not a.possible(z^1<<i):z^=1<<i
            w=sum(1<<i for i,k in enumerate(tests) if k&z and k&z!=z)
            assert w and not w&y
            rows.append(w);bad=True
        if not bad:break
    return dict(size=len(selected),queries=[list(a.queries[tests[j]]) for j in selected],
        separations=pairs,extra=len(rows)-pairs,**info,bins=a.partition(groups.values(),a.full))
def conditional(a,lower,upper,clique):
    # A node needs at least as many leaves as the number of surviving members
    # of any incompatible clique. Also use a deterministic greedy packing.
    alltests=list(a.queries);flags=sum(1<<i for i in clique)
    candidates=[q for q in a.ok if not any(a.full==k for k in q)]
    # Equal coverage or a superset is always sufficient for an already known cue.
    missing=[tuple(a.full^w for w in undominated(q)) for q in candidates]
    @lru_cache(None)
    def agree(y):return all(any(not w&y for w in opt) for opt in missing)
    @lru_cache(None)
    def lowerbound(y):
        if agree(y):return 1
        z=(y&flags).bit_count()
        b=y;c=0
        while b:
            i=max(onebits(b),key=lambda j:(b&a.conflict[j]).bit_count())
            c+=1;b&=a.conflict[i]
        return max(z,c,2)
    @lru_cache(None)
    def judge(y,h):
        if agree(y):return -1
        if h<=0 or (y&flags).bit_count()>(1<<h):return None
        cap=1<<(h-1);split={};stops=[]
        if h==1:
            for j,k in enumerate(alltests):
                if agree(y&k) and agree(y&~k):return j
            return None
        for j,k in enumerate(alltests):
            b=y&k;c=y^b
            if not b or not c or b in split or c in split:continue
            split[b]=j
            if (b&flags).bit_count()>cap or (c&flags).bit_count()>cap:continue
            left=lowerbound(b)
            if left>cap:continue
            right=lowerbound(c)
            if right>cap:continue
            stops.append((max(left,right),left+right,max(b.bit_count(),c.bit_count()),j,b,c))
        for _,_,_,j,b,c in sorted(stops):
            if judge(b,h-1) is not None and judge(c,h-1) is not None:return j
        return None
    def trace(y,h):
        j=judge(y,h);assert j is not None
        if j<0:return dict(leaf=hex(y),n=y.bit_count(),moves=a.select(y))
        k=alltests[j]
        return dict(n=y.bit_count(),probe=list(a.queries[k]),yes=trace(y&k,h-1),no=trace(y&~k,h-1))
    for h in range((lower-1).bit_length(),upper+1):
        if judge(a.full,h) is not None:
            out=dict(size=h,tree=trace(a.full,h),nodes=judge.cache_info().currsize,checked=agree.cache_info().currsize)
            agree.cache_clear();judge.cache_clear();lowerbound.cache_clear()
            return out
    raise AssertionError('fixed upper bound violated')
def evaluate(name):
    t=perf_counter();f=(BIN/name/'panel.npz') if name!='reference' else CP/'availability.npz'
    v=np.load(f)['feasible'][2,0,1,2,:,:,1,2:8].transpose(0,2,1)
    a=Messages(v)
    print(name,'maps',len(a.rules),len(a.queries),flush=True)
    k,stats=minimal(a.coverage,len(a.rules))
    clique=a.clique(a.full)
    print('cover',len(k),stats,len(clique),round(perf_counter()-t,3),flush=True)
    z=fixed(a)
    print('probes',z['size'],z['visited'],round(perf_counter()-t,3),flush=True)
    tree=conditional(a,len(k),z['size'],clique)
    print('adaptive',tree['size'],tree['nodes'],round(perf_counter()-t,3),flush=True)
    if name=='reference':assert (len(k),z['size'],tree['size'])==(8,7,4)
    g=dict(source=sha(f),feasible=int(v.any(2).sum()),builds=len(v),tilts=v.shape[-1],class_limit=stats,
           encoding=len(k),clique=clique,assignment=a.partition([a.rules[i] for i in k],a.full),fixed=z,adaptive=tree,
           seconds=perf_counter()-t)
    put(BIN/(name+'_probes.json'),g)
    return g
if __name__=='__main__':
    for y in sys.argv[1:] or ['reference','angle290','angle350','check320']:evaluate(y)
