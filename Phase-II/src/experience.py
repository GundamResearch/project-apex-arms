"""CP1. Exact finite-horizon learning from a single observable performance bit.
Every action retains its own consequences. No simulation or discounting in this file.
"""
from io_apex import *
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
from time import perf_counter
from collections import Counter
import numpy as np
import math
CP=OUT/'object/allocation/axis_choice/experience'
@lru_cache
def tables():
    m=get(CP/'table.json')
    z=CP/'availability.npz'
    assert sha(z)==m['sha256']
    with np.load(z,allow_pickle=False) as a:u=a['feasible']
    assert u.dtype==np.bool_ and list(u.shape)==m['shape']
    return m['panel'],u
def library(rom=60,norm=0,shape=1,mu=1.,power=1.,start=40,number=6):
    p,x=tables()
    i=p['rom'].index(rom);k=p['friction'].index(mu);l=p['power'].index(power)
    m=p['kg'].index(start);j=p['aspect'].index(shape) if isinstance(shape,float) else shape
    return x[i,norm,k,l,:,:,j,m:m+number].transpose(0,2,1)
def outcomes(mode,rom=60,norm=0,shape=1):
    # rows conditional on each visible length or visible build, containing
    # possible fixed lifetime identities, announced cues and all 11 actions.
    p,x=tables()
    i=p['rom'].index(rom);w=x[i,norm,:,:,:,:,shape,:]
    if mode=='allocation':
        v=w[1,2,:,:,2:8].transpose(0,2,1).reshape(11,15,6,11)
        kg=np.broadcast_to(np.arange(40,100,10),v.shape[:3])
        return v,kg,[str(k) for k in p['mm']]
    if mode=='length':
        v=w[1,2,:,:,2:8].reshape(11,15,11,6).transpose(1,0,3,2)
        kg=np.broadcast_to(np.arange(40,100,10),v.shape[:3])
        return v,kg,[str(k) for k in p['percent']]
    if mode=='grip':a=range(3);b=[2];c=[0]
    elif mode=='power':a=[1];b=range(5);c=[0]
    elif mode=='calibration':a=[1];b=[2];c=range(-2,3)
    elif mode=='joint':a=range(3);b=range(5);c=[0]
    elif mode=='power_read':a=[1];b=range(5);c=range(-2,3)
    elif mode=='all':a=range(3);b=range(5);c=range(-2,3)
    else:raise KeyError(mode)
    z=[];m=[];names=[]
    for f,j,k in product(a,b,c):
        z.append(w[f,j,:,:,2+k:8+k].transpose(0,2,1))
        m.append(np.arange(40,100,10)+10*k)
        names.append(str((p['friction'][f],p['power'][j],k*10)))
    y=np.stack(z,axis=1)
    return y,np.broadcast_to(np.array(m),y.shape[:3]),names
def code(row):return int.from_bytes(np.packbits(row,bitorder='little').tobytes(),'little')
def choices(v):
    mask=[]
    for matrix in v.transpose(1,2,0):
        d={}
        for j,t in enumerate(matrix):
            d.setdefault(code(t),[]).append(4*j-20)
        mask.append(d)
    return mask
def closure(start,flat,cap=1000000):
    # Uniform posterior on a set of possible fixed types. All possible
    # response-conditioned subproblems, not just those visited by one policy.
    states={start:1,0:0};visit=[0,start]
    for s in visit:
        if s.bit_count()<2:continue
        for q in flat:
            x=s&q
            if x and x!=s:
                for v in [x,s^x]:
                    if v not in states:
                        states[v]=len(visit);visit.append(v)
                if len(visit)>cap:raise OverflowError(len(visit))
    return visit,states
def total(m,row):
    z=0
    while m:
        p=m&-m;m^=p;z+=row[p.bit_length()-1]
    return z
def optimal(v,payoff,horizon=24,extra=False,cap=1000000):
    assert v.ndim==3 and v.shape[:2]==payoff.shape and v.dtype==np.bool_
    assert np.all(payoff>0) and payoff.dtype.kind in 'iu'
    r,n,g=v.shape
    options=choices(v)
    start=(1<<r)-1
    masks={q for d in options for q in d}
    sets,num=closure(start,masks,cap)
    R=[]
    for row in payoff.T.tolist():
        R.append(list(map(int,[total(j,row) for j in sets])))
    pairs=[]
    for i,group in enumerate(options):
        for s in sets:
            t={}
            for m,labels in group.items():
                k=num[s&m];j=num[s^s&m]
                t[k]=(k,j,R[i][k],labels[0])
            pairs.append(tuple(t.values()))
    B=len(sets)
    slices=[pairs[i*B:(i+1)*B] for i in range(n)]
    prior=sum(max(k[2] for k in group[1]) for group in slices)
    u=v*payoff[:,:,None]
    informed=int(u.max(2).sum())
    fixed=int(u.sum((0,1)).max())
    known=int(u.sum(1).max(1).sum())
    assert informed>=max(known,prior) and fixed<=min(known,prior)
    # Sums over all cue sequences of a given length, across initial types.
    prev=[0]*B;gprev=[0]*B;local=[[0]*B for i in range(n)]
    scale=1;records=[];first=[]
    for h in range(1,horizon+1):
        now=[0]*B;greedy=[0]*B
        for i,group in enumerate(slices):
            at=local[i];after=[0]*B
            for s,items in enumerate(group):
                if s==0:continue
                best=-1;here=-1;close=-1;win=-1;chosen=None;myopic=-1
                for j,k,score,label in items:
                    p=score*scale
                    full=p+prev[j]+prev[k]
                    mem=p+at[j]+at[k]
                    w=p+gprev[j]+gprev[k]
                    if full>best or (full==best and score>chosen[0]):
                        best=full;chosen=score,label,j
                    if mem>win:win=mem
                    if score>here:here=score;close=w;myopic=full
                    elif score==here:close=max(close,w);myopic=max(myopic,full)
                after[s]=(n-1)*at[s]+win
                now[s]+=best;greedy[s]+=close
                if s==1 and extra:
                    first.append(dict(count=h,cue=i,max_now=here,chosen=chosen[1],immediate=chosen[0],
                      loss=here-chosen[0],strict=int(best>myopic),margin=str(F(best-myopic,r*scale)),
                      start_success=hex(sets[chosen[2]])))
            local[i]=after
        unit=h*scale
        row=dict(trials=h,den=r*n*scale*h,partition=B-1,fixed=fixed*unit,
                 informed_fixed=known*unit,rule=prior*unit,local=sum(c[1] for c in local),
                 greedy=greedy[1],learn=now[1],ideal=informed*unit)
        assert row['fixed']<=row['rule']<=min(row['greedy'],row['local'])<=max(row['greedy'],row['local'])<=row['learn']<=row['ideal'],row
        if h==1:assert row['learn']==row['rule']
        records.append(row)
        prev=now;gprev=greedy;scale*=n
    return records,first
MEASURES=['fixed','informed_fixed','rule','local','greedy','learn','ideal']
def combine(rows):
    den=sum(z['den'] for z in rows);g=dict(trials=rows[0]['trials'],den=str(den),partition=sum(z['partition'] for z in rows))
    assert len({z['trials'] for z in rows})==1
    for name in MEASURES:
        v=sum(z[name] for z in rows)
        g[name]=v/den;g['sum_'+name]=str(v)
    return g
def experiment(mode,rom=60,norm=0,shape=1,value='success',horizon=24,extra=False,subset=None,cap=100000):
    v,m,names=outcomes(mode,rom,norm,shape)
    if value=='success':m=np.ones_like(m)
    elif value!='mass':raise ValueError(value)
    out=[];decisions=[]
    for j in range(len(v)) if subset is None else subset:
        a,b=optimal(v[j],m[j],horizon,extra,cap)
        out.append(a)
        if extra:decisions.extend(dict(visible=j,**q) for q in b)
    combined=[combine(q) for q in zip(*out)]
    return combined,out,decisions
if __name__=='__main__':
    for mode in ['allocation','length','grip','power','calibration','joint','power_read']:
        t=perf_counter()
        p,_,d=experiment(mode,extra=True)
        print(mode,[round(p[-1][k],6) for k in MEASURES],p[-1]['partition'],sum(x['strict'] for x in d if x['count']==24),round(perf_counter()-t,3),flush=True)
