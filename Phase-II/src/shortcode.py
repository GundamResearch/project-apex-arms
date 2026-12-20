"""CP2c. Exact message sizes and adaptive binary calibrations.
A required hit means preserving a possible opportunity at every known mass.
The subject need not report whether the opportunity exists.
"""
from experience import *
from itertools import combinations
import sys
def onebits(w):
    while w:
        t=w&-w;yield t.bit_length()-1;w-=t
def undominated(z):
    result=[]
    for b in sorted(set(z),key=lambda t:(-t.bit_count(),t)):
        if b and not any((b&k)==b for k in result):result.append(b)
    return tuple(result)
def harder(items):
    out=[]
    for b in sorted(set(items),key=lambda i:(i.bit_count(),i)):
        if not any(d&b==d for d in out):out.append(b)
    return tuple(out)
def solve_sets(requirements):
    # Exact hitting set, independent of a maximum clique lower bound.
    allrows=harder(requirements)
    assert 0 not in allrows
    @lru_cache(None)
    def smallest(rows):
        if not rows:return ()
        best=None
        for k in onebits(rows[0]):
            trial=(k,)+smallest(tuple(r for r in rows if r&(1<<k)==0))
            if best is None or (len(trial),trial)<(len(best),best):best=trial
        return best
    ans=smallest(allrows)
    assert all(any((1<<j)&b for j in ans) for b in allrows)
    count=smallest.cache_info().currsize
    smallest.cache_clear()
    return ans,len(allrows),count
class Messages:
    def __init__(self,v):
        self.v=v
        self.n,self.c,self.a=v.shape
        n=self.n
        full=(1<<n)-1;self.full=full
        chosen={}
        for c in range(self.c):
            for a in range(self.a):
                mask=code(v[:,c,a])
                if mask and mask!=full and full^mask not in chosen:chosen.setdefault(mask,(c,a))
        self.queries=chosen
        masks=[];active=[full]
        for i,row in enumerate(v.transpose(1,0,2)):
            yes=row.any(1)
            table=tuple(code(a|~yes) for a in row.T)
            masks.append(table)
            active=undominated(x&t for x in active for t in undominated(table))
        self.ok=masks;self.rules=active
        self.coverage=tuple(sum(1<<j for j,a in enumerate(active) if a>>k&1) for k in range(n))
        self.clone=tuple(sum(1<<t for t,s in enumerate(chosen) if s>>k&1) for k in range(n))
        self.conflict=[sum(1<<j for j,a in enumerate(self.coverage) if a&b==0) for b in self.coverage]
        self.mem={}
    def possible(self,m):
        return any(k&m==m for k in self.rules)
    def select(self,m):
        r=[next(j for j,w in enumerate(q) if w&m==m) for q in self.ok]
        z=self.v[list(onebits(m))]
        np.testing.assert_array_equal(z[:,list(range(self.c)),r],z.any(2))
        return r
    def optimal(self,groups):
        x,_,_=solve_sets([self.signature(b) for b in groups])
        return [self.rules[k] for k in x]
    def intervals(self,groups):
        covered=[]
        for b in groups:
            assert self.possible(b)
            if covered and self.possible(covered[-1]|b):covered[-1]|=b
            else:covered.append(b)
        # longest feasible prefix is optimal for hereditary bins; verify by backward DP
        n=len(groups);f=[0]*(n+1)
        for i in range(n-1,-1,-1):
            m=0;f[i]=n
            for j in range(i,n):
                m|=groups[j]
                if not self.possible(m):break
                f[i]=min(f[i],1+f[j+1])
        assert f[0]==len(covered)
        return covered
    def signature(self,b):return sum(1<<j for j,s in enumerate(self.rules) if (b&s)==b)
    def clique(self,m):
        # Use for a small number of explicit witnesses only.
        import networkx as nx
        ids=list(onebits(m));G=nx.Graph()
        G.add_nodes_from(ids)
        G.add_edges_from((i,j) for i,j in combinations(ids,2) if self.conflict[i]>>j&1)
        y,n=nx.max_weight_clique(G,weight=None)
        assert len(y)==n and all(not self.possible((1<<i)|(1<<j)) for i,j in combinations(y,2))
        return sorted(y)
    def independent(self,m):
        # Any pair with incompatible messages must be distinguished. If a leaf
        # still has no common action, add its entire conflict and re-solve.
        problems=[self.clone[i]^self.clone[j] for i,j in combinations(onebits(m),2) if self.conflict[i]>>j&1]
        pairs=len(problems);extra=0
        while True:
            indexes,n,visits=solve_sets(problems)
            key=sum(1<<j for j in indexes);groups={}
            for i in onebits(m):
                k=self.clone[i]&key
                groups[k]=groups.get(k,0)|(1<<i)
            failures=0
            for g in groups.values():
                if self.possible(g):continue
                # extract a minimal infeasible subset; every successful test set
                # has to include some query that splits it.
                y=g
                for i in onebits(g):
                    if not self.possible(y^(1<<i)):y^=1<<i
                w=sum(1<<j for j,b in enumerate(self.queries) if (b&y) and (b&y)!=y)
                assert w and not w&key
                problems.append(w);failures+=1
            if not failures:break
            extra+=failures
        tests=list(self.queries)
        return dict(pairs=pairs,extra=extra,cores=n,nodes=visits,depth=len(indexes),
             probes=[list(self.queries[tests[j]]) for j in indexes],covers=self.partition(groups.values(),m))
    def adaptive(self,m,start,until=18,compact=True):
        counters=Counter()
        tests=list(self.queries)
        @lru_cache(None)
        def options(y):
            counters['subproblems']+=1
            d={}
            for i,k in enumerate(tests):
                a=y&k
                if not a or a==y or (y^a) in d:continue
                d.setdefault(a,i)
            ordered=[]
            for a,i in d.items():
                b=y^a
                ordered.append((int(not self.possible(a))+int(not self.possible(b)),max(a.bit_count(),b.bit_count()),a,i))
            return tuple((a,i) for _,_,a,i in sorted(ordered))
        @lru_cache(None)
        def opt(y,h):
            counters['nodes']+=1
            if self.possible(y):return 0,1,None
            if h<1:return None
            winner=None
            for a,i in options(y):
                b=y^a
                if h<=1 and not(self.possible(a) and self.possible(b)):continue
                if h<=2 and (not self.possible(a)) and (not self.possible(b)) and h==1:continue
                l=opt(a,h-1)
                if l is None:continue
                r=opt(b,h-1)
                if r is None:continue
                z=(l[0]+r[0]+y.bit_count(),l[1]+r[1],i)
                if winner is None or z<winner:winner=z
                if not compact or z[1]==2:return winner
            return winner
        def follow(y,h):
            z=opt(y,h)
            if z[2] is None:return dict(n=y.bit_count(),leaf=hex(y),moves=self.select(y))
            k=tests[z[2]];hit=k&y
            return dict(n=y.bit_count(),probe=list(self.queries[k]),yes=follow(hit,h-1),no=follow(y^hit,h-1))
        for k in range(start,until+1):
            z=opt(m,k)
            if z:
                data=dict(depth=k,count=z[0],leaves=z[1],tree=follow(m,k),**dict(counters))
                opt.cache_clear();options.cache_clear()
                return data
        raise RuntimeError((m,start,until))
    def partition(self,sets,m):
        groups=[];remain=m
        for w in sets:
            y=w&remain
            if y:
                groups.append(dict(types=hex(y),count=y.bit_count(),moves=self.select(y)))
                remain^=y
        assert not remain
        return groups
    def message(self,m,tree=True):
        arbitrary=self.optimal([1<<i for i in onebits(m)])
        clique=self.clique(m);n=len(arbitrary)
        print('types',m.bit_count(),'lower',len(clique),'min',n,'clique',clique,flush=True)
        indep=self.independent(m)
        print('tests',indep['depth'],indep['nodes'],indep['extra'],flush=True)
        item=dict(minimum=n,examples=clique,partition=self.partition(arbitrary,m),fixed=indep)
        if tree:
            z=self.adaptive(m,(n-1).bit_length(),indep['depth'])
            print('tree',z['depth'],z['leaves'],z['count'],z['nodes'],flush=True)
            item['adaptive']=z
        return item
def main():
    t=perf_counter();v=library()
    k=Messages(v)
    print(len(k.rules),len(k.queries))
    all0=k.message(k.full)
    alloc=[sum(1<<i for i in range(j,165,15)) for j in range(15)]
    only=k.optimal(alloc);ordered=k.intervals(alloc)
    print('only exchange',len(only),len(ordered),flush=True)
    bins=k.partition(ordered,k.full)
    v1=[]
    for j in range(11):
        body=((1<<15)-1)<<(15*j)
        r=k.message(body)
        m=k.intervals([1<<i for i in onebits(body)])
        v1.append(dict(known_scale=j,**r,sorted_bins=k.partition(m,body)))
    info=dict(whole=all0,maximal=len(k.rules),queries=len(k.queries),only_allocation=k.partition(only,k.full),sorted_bins=bins,
        by_length=v1,seconds=perf_counter()-t,design=get(CP/'table.json')['sha256'])
    put(CP/'messages.json',info)
    print('seconds',info['seconds'])
if __name__=='__main__':main()
