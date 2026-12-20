"""One anatomical report based on both coordinates. No third-party dependencies."""
from itertools import product
from time import perf_counter

def options(grid):
    """Grid is a list (masses) of lists of integers, one bit per feasible design."""
    factors=[]
    for t,cols in enumerate(grid):
        keep={}
        for i in sorted(range(len(cols)),key=lambda j:-cols[j].bit_count()):
            v=cols[i]
            if not any(v&~w==0 for w in keep):keep[v]=i
        pairs=[((x|y).bit_count(),x&~y,y&~x,keep[x],keep[y]) for x,y in product(keep,keep)]
        pairs.sort(reverse=True)
        best=pairs[0][0];free=max(v.bit_count() for v in keep)
        factors.append((best-free,t,best,pairs))
    return sorted(factors,reverse=True)

def score(grid,commands):
    n=max((v.bit_length() for a in grid for v in a),default=0)
    residue=0
    for i in range(n):
        residue+=max(sum((a[k]>>i)&1 for a,k in zip(grid,row)) for row in commands)
    return residue

def walk(grid,lower,ceiling=25000000):
    seq=options(grid)
    n=len(seq)
    cap=sum(x[2] for x in seq)
    pairs=[[(maxi-v,x,y,i,j) for v,x,y,i,j in a if maxi-v<=cap-lower] for _,_,maxi,a in seq]
    # At the first task that actually has competing choices, fix orientation.
    pairs[0]=[row for row in pairs[0] if row[-2]<=row[-1]]
    states=tries=0
    best=lower-1;wit=None;path=[None]*n
    # p[j] encodes sites with signed difference >= j+1. q[j] encodes <= -1-j.
    def explore(t,p,q,val):
        nonlocal states,tries,best,wit
        states+=1
        if states>ceiling:raise RuntimeError((states,tries,best))
        for loss,x,y,i,j in pairs[t]:
            if val-loss<=best:break
            tries+=1
            u=val-loss-((x&q[0])|(y&p[0])).bit_count()
            if u<=best:continue
            path[seq[t][1]]=i,j
            if t==n-1:
                best=u;wit=tuple(zip(*path))
                continue
            # Add one on x and subtract one on y.
            L=(p[0]&~y)|(p[1]&y)|(x&~q[0])
            R=(q[0]&~x)|(q[1]&x)|(y&~p[0])
            r=(L,)+tuple((a&~y)|(b&x)|(c&y) for a,b,c in zip(p[1:-1],p,p[2:]))+(0,)
            s=(R,)+tuple((a&~x)|(b&y)|(c&x) for a,b,c in zip(q[1:-1],q,q[2:]))+(0,)
            explore(t+1,r,s,u)
    empty=(0,)*(n+1)
    explore(0,empty,empty,cap)
    assert wit and score(grid,wit)==best
    return dict(value=best,choices=wit,visited=states,tries=tries,independent=cap)
