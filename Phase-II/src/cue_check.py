"""Portable proof by optimistic task-wise relaxation. Standard library only."""
from itertools import product
from time import perf_counter
import json
def dominated(seq):
    """Remove a row if a single surviving command weakly improves all of its levels."""
    keep=[]
    for z in sorted(set(map(tuple,seq)),key=sum,reverse=True):
        if not any(all(v>=u for v,u in zip(y,z)) for y in keep):
            keep.append(z)
    return keep

def relaxation(table):
    # Each task is a list of commands, each command gives one count at each level.
    tables=[dominated(x) for x in table];n=len(tables[0][0])
    spread=[sum(max(y)-min(y) for y in v) for v in zip(*(list(zip(*x)) for x in tables))]
    order=sorted(range(n),key=spread.__getitem__,reverse=True)
    # A bit has two names so we can anchor an arbitrary level in either half.
    on=[i for i in order if spread[i]]
    factors=[];loss=[];constant=0
    for a in tables:
        if len(a)==1:
            constant+=sum(a[0])
            continue
        pairs=list(product(a,a))
        top=[];bottom=[];reduce=[]
        for x,y in pairs:
            top.append(sum(map(max,x,y)))
            bottom.append(sum(map(min,x,y)))
        for i in on:
            high=[max(x[i],y[i]) for x,y in pairs]
            q=[v-x[i] for v,(x,y) in zip(high,pairs)]
            r=[v-y[i] for v,(x,y) in zip(high,pairs)]
            reduce.append((q,r))
        loss.append(reduce)
        factors.append((top,bottom))
    return n,constant,on,factors,loss

def count_bound(table,target,ceiling=1000000):
    n,constant,on,factors,loss=relaxation(table)
    if not factors:
        assert constant==target
        return 1<<(n-1),0
    needed=target-constant
    visits=0
    def node(k,sets,cap):
        nonlocal visits
        visits+=1
        if visits>ceiling:raise RuntimeError(visits)
        if cap<needed:return 0
        if k==len(on):
            assert cap==needed,(cap,needed)
            return 1
        slack=cap-needed
        new=[];floor=0
        for j,(a,peak) in enumerate(sets):
            lim=peak-slack
            options=[t for t in a if t[0]>=lim]
            floor+=max(t[1] for t in options)
            new.append((options,peak))
        if floor>=needed and cap==needed:return 1<<(len(on)-k)
        total=0
        for bit in range(2 if k else 1):
            nxt=[];base=cap
            for j,(a,peak) in enumerate(new):
                x,y=loss[j][k]
                if bit:x,y=y,x
                vals=[(u-x[i],v+y[i],i) for u,v,i in a]
                hi=max(t[0] for t in vals)
                base+=hi-peak
                if base<needed:break
                nxt.append((vals,hi))
            if base>=needed:total+=node(k+1,nxt,base)
        return total
    initial=[(list(zip(a,b,range(len(a)))),max(a)) for a,b in factors]
    result=node(0,initial,sum(u[1] for u in initial))
    assert result>0
    return result<<(n-len(on)),visits
