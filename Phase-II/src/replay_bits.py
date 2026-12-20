"""Portable message-size and decision-tree verification using only Python.
Input is a finite mechanical catalogue, not a certificate of anatomy.
"""
from pathlib import Path
from itertools import combinations,product
from functools import lru_cache
from math import comb
from time import perf_counter
import sys,json,csv
def read(path):
    with (path/'moves.csv').open('r',encoding='utf-8') as f:
        records=list(csv.DictReader(f))
    table=[[None]*6 for i in range(165)]
    for z in records:
        i=int(z['id'])
        assert float(z['shaft_scale'])==90+5*(i//15)
        assert int(z['exchange_mm'])==10*(i%15-7)
        c=range(40,100,10).index(int(z['kg']))
        assert table[i][c] is None
        moves=[range(-20,21,4).index(int(k)) for k in z['tilt_deg'].split()]
        assert moves==sorted(set(moves))
        table[i][c]=frozenset(moves)
    assert len(records)==990 and sum(bool(a) for w in table for a in w)==588
    return table,json.loads((path/'decisions.json').read_text(encoding='utf-8'))
def run(path):
    now=perf_counter();moves,info=read(path)
    base=info['whole']
    group=frozenset(range(len(moves)))
    loads=range(6);turns=range(11)
    def allowed(ids,c):
        valid=set(turns)
        for i in ids:
            if moves[i][c]:valid.intersection_update(moves[i][c])
        return valid
    def agreement(ids):return all(allowed(ids,c) for c in loads)
    def verify_rows(data):
        ids=frozenset(i for i in group if int(data.get('types',data.get('leaf')),16)&(1<<i))
        assert ids
        for mass,idx in enumerate(data['moves']):
            assert idx in allowed(ids,mass)
        return ids
    def partition(rows):
        seen=set()
        for a in rows:
            z=verify_rows(a)
            assert not seen.intersection(z)
            seen.update(z)
        assert seen==group
    # Mutually incompatible builds plus a working assignment.
    for i,j in combinations(base['examples'],2):assert not agreement((i,j))
    assert len(base['examples'])==len(base['partition'])==8
    partition(base['partition'])
    # With only exchange available every bucket must include all lengths.
    labels=[14,10,8,6,4,1,12,11,7,2]
    for i,j in combinations(labels,2):assert not agreement([k for k in group if k%15 in (i,j)])
    assert len(info['sorted_bins'])==len(labels)
    partition(info['sorted_bins'])
    for entry in info['sorted_bins']:
        s=verify_rows(entry);d={i%15 for i in s}
        assert d==set(range(min(d),max(d)+1)) and len(s)==11*len(d)
    length=sum(max(sum(a in moves[j*15+d][c] for d in range(15)) for a in turns) for j,c in product(range(11),loads))
    exchange=sum(max(sum(a in moves[j*15+d][c] for j in range(11)) for a in turns) for d,c in product(range(15),loads))
    print('Opportunities. Scale',length,'exchange',exchange,'full',588)
    assert (length,exchange)==(499,588)
    print('Minimum arbitrary messages',8,'ordered exchange bins',10)
    def trace(a,s):
        if 'leaf' in a:
            assert s==verify_rows(a)
            return 0,0
        c,k=a['probe'];u=frozenset(i for i in s if k in moves[i][c])
        n,p=trace(a['yes'],u);m,q=trace(a['no'],s-u)
        return 1+max(n,m),len(s)+p+q
    depth,steps=trace(base['adaptive']['tree'],group)
    assert depth==4 and steps==515
    probes=base['fixed']['probes']
    assert len(probes)==7
    partitions={}
    for i in group:
        key=tuple(a in moves[i][c] for c,a in probes)
        partitions.setdefault(key,set()).add(i)
    assert all(agreement(s) for s in partitions.values())
    print('Adaptive upper bound',depth,'mean',round(steps/165,6),'fixed upper bound',len(probes))
    candidates=[]
    for c,a in product(loads,turns):
        pos=frozenset(i for i in group if a in moves[i][c])
        if pos and pos!=group and pos not in candidates and group-pos not in candidates:candidates.append(pos)
    assert len(candidates)==35
    @lru_cache(None)
    def possible(s,k):
        if agreement(s):return True
        if k==0:return False
        for z in candidates:
            u=s&z
            if u and u!=s and possible(u,k-1) and possible(s-u,k-1):return True
        return False
    assert not possible(group,3)
    print('Depth three impossible. Explicit finite subsets',possible.cache_info().currsize)
    # Test all six-split schedules without using the original hitting-set solver.
    forbidden=[(i,j) for i,j in combinations(group,2) if not agreement((i,j))]
    uncut=[sum(1<<p for p,(i,j) in enumerate(forbidden) if (i in s)==(j in s)) for s in candidates]
    left=0
    for a,b,c,d,e,f in combinations(uncut,6):
        assert a&b&c&d&e&f
        left+=1
    assert left==comb(35,6)
    print('Unresolved incompatible pairs for all',left,'fixed schedules of length six.')
    print('PASS',round(perf_counter()-now,4),'s')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python without -O to enable assertions')
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent)
