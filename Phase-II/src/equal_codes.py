"""Exact, integer decision costs for matched report capacities on the fine grid."""
from io_apex import *
import numpy as np,pandas as pd
from itertools import combinations
from math import comb
from time import perf_counter
D=OUT/'object/allocation/axis_choice/experience/dense/availability/angle320'
Z=D/'equal'
N0=21
def panel():
    f=D/'panel.npz'
    assert sha(f)==get(D/'metrics.json')['sha']
    raw=np.load(f,allow_pickle=False)['feasible']
    a=raw[...,2:8].reshape(5,2,3,5,21,29,41,3,6)
    B=a.transpose(0,1,2,3,7,4,5,8,6).reshape(450,21,29,6,41)
    assert B.dtype==bool
    df=pd.read_csv(D/'dimensions.csv')
    main=df.index[(df.rom==60)&(df.norm==0)&(df['mu']==1)&(df.power==1)&(df['shape']==.7)].tolist()
    assert len(main)==1 and main[0]==np.ravel_multi_index((2,0,1,2,1),(5,2,3,5,3)),main
    return B,df,main[0]
def dim(v,axis):
    return v.sum(1 if axis==0 else 0,dtype=np.int32)
def gain(a):
    n=len(a)
    # Values for every possible interval [first,last).
    pref=np.vstack([np.zeros_like(a[:1]),a.cumsum(0)])
    dp=np.zeros((n+1,n+1),np.int64)
    for i in range(n):dp[i,i+1:]=(pref[i+1:]-pref[i]).max(2).sum(1)
    return dp
def rule(a,ends):
    order=np.array(sorted(range(41),key=lambda i:(abs(i-20),i)))
    A=np.zeros((len(a),6),np.int32)
    for i,j in zip([0,*ends[:-1]],ends):
        assert j>i
        scores=a[i:j].sum(0)
        A[i:j]=order[scores[:,order].argmax(1)]
    return A
def check(a,A):
    return np.take_along_axis(a,A[...,None],axis=-1).sum((-1,-2,-3))
def exact(g):
    n=len(g)-1
    dp=np.full((n+1,n+1),-9999999999,'i8')
    cut=np.full_like(dp,-1)
    dp[0,0]=0
    for h in range(1,n+1):
        for stop in range(h,n+1):
            z=dp[h-1,:stop]+g[:stop,stop]
            j=z.argmax()
            dp[h,stop]=z[j];cut[h,stop]=j
        p=n;end=[]
        for k in reversed(range(1,h+1)):
            end.append(int(p))
            p=cut[k,p]
        assert p==0
        yield int(dp[h,n]),end[::-1]
def row(n,val,ends,**kw):
    return dict(**kw,b=n,count=int(val),stops=' '.join(str(k) for k in ends))
def exhaustive(v,b):
    n=len(v);best=-1
    for split in combinations(range(1,n),b-1):
        q=sum(v[l:r].sum(0).max(1).sum() for l,r in zip((0,)+split,split+(n,)))
        best=max(q,best)
    return int(best)
def readout(matrix,z=0):
    return ' '.join(str(j-20) for j in matrix[z])
def run():
    t=perf_counter()
    Z.mkdir(parents=True,exist_ok=True)
    B,df,main=panel()
    rows=[];meta=[];trans=[];rules=[]
    for k,(name,oracle) in enumerate([('length','known_length'),('allocation','known_allocation')]):
        V=B.sum(2 if k==0 else 1,dtype=np.int32)
        govt=np.zeros((V.shape[1]+1,)*2,dtype='i8')
        for j,v in enumerate(V):
            z=gain(v)
            govt+=z
            s=list(exact(z))
            assert s[0][0]==df.only_mass[j] and s[-1][0]==df[oracle][j]
            assert min(np.diff([x[0] for x in s]))>=0
            for b,(tot,ends) in enumerate(s[:N0],1):
                rows.append(row(b,tot,ends,axis=name,condition=j))
                if j==main:
                    A=rule(v,ends)
                    assert check(v,A)==tot
                    if b<=4:assert exhaustive(v,b)==tot
                    for lo,hi in zip([0,*ends[:-1]],ends):
                        rules.append(dict(axis=name,b=b,first=lo,last=hi-1,tilt=readout(A,lo)))
                    scores=check(V,np.broadcast_to(A,V.shape[:3]))
                    for i,m in enumerate(scores):trans.append(dict(axis=name,condition=i,b=b,count=int(m)))
        merged=V.sum(0)
        for cond,z in [('one_encoder',govt),('one_policy',gain(merged))]:
            for b,(tot,ends) in enumerate(exact(z),1):
                if b>N0:break
                if cond=='one_policy': assert check(merged,rule(merged,ends))==tot
                meta.append(row(b,tot,ends,axis=name,condition=cond))
    for f,a in [('probes',rules),('optima',rows),('shared',meta),('transfer',trans)]:dump(Z/(f+'.csv'),a)
    summary=[]
    for group,dat in [('retuned',rows),('shared',meta),('transfer',trans)]:
        a=pd.DataFrame(dat).pivot(index=['b','condition'],columns='axis',values='count')
        a['diff']=a.allocation-a.length
        for b,x in a.reset_index().groupby('b'):
            if group=='shared':continue
            d=x['diff']
            r=x[x.condition==main].iloc[0]
            output=dict(group=group,b=b,allocation=r.allocation,length=r.length,win=(d>0).sum(),loss=(d<0).sum(),
               tie=(d==0).sum(),minimum=d.min(),maximum=d.max(),all_alloc=int(x.allocation.sum()),all_len=int(x.length.sum()))
            assert b!=1 or not (d!=0).any()
            summary.append(output)
    dump(Z/'comparison.csv',summary)
    report=dict(main=main,n=len(B),cells=B.size,known_offers=B.shape[3],seconds=perf_counter()-t,source=sha(D/'panel.npz'))
    put(Z/'exact.json',report)
    print(report)
    print(pd.DataFrame(summary).query('b in [1,2,4,8,16,21]').to_string(index=False))
if __name__=='__main__':run()
