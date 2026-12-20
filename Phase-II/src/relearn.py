"""CP1d. Explicit conditional histories. Independent payoff and action replay."""
from io_apex import OUT,dump,get,put,sha
from time import perf_counter
from fractions import Fraction as F
from collections import Counter
from itertools import product
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import os,numpy as np,pandas as pd
DIR=OUT/'object/allocation/axis_choice/experience'
BASE=DIR/'forward'
@lru_cache(maxsize=1)
def read():
    path=DIR/'availability.npz';assert get(DIR/'table.json')['sha256']==sha(path)
    with np.load(path,allow_pickle=False) as z:return np.ascontiguousarray(z['feasible'][2,0,:,:,:,:,1])
def gather(mode,j,value):
    z=read()
    if mode=='allocation':ids=[(1,2,i,0) for i in range(j*15,(j+1)*15)]
    if mode=='length':ids=[(1,2,i,0) for i in range(j,165,15)]
    if mode=='grip':ids=[(k,2,j,0) for k in range(3)]
    if mode=='power':ids=[(1,k,j,0) for k in range(5)]
    if mode=='calibration':ids=[(1,2,j,k) for k in range(-2,3)]
    v=np.stack([z[q,k,i,:,2+t:8+t].T for q,k,i,t in ids])
    m=np.stack([np.arange(4+t,10+t)*10 for _,_,_,t in ids])
    return v,m if value=='mass' else np.ones_like(m)
class Act:
    def __init__(self,v,m):
        self.r=r=len(v);self.start=tuple(range(r))
        self.v=v.tolist();self.m=m.tolist()
        self.open={};self.decision={}
        self.ceiling=int((m*v.any(2)).sum())
        self.rule=int((v*m[:,:,None]).sum(0).max(1).sum())
        self.reducible=int((v.any(2).sum(0)>v.sum(0).max(1)).sum())
        self.chain=0
        for c in range(6):
            groups=[{i for i in self.start if self.v[i][c][j]} for j in range(11)]
            self.chain+=int(all(x<=y or y<=x for x in groups for y in groups))
        assert self.chain+self.reducible<=6 and (self.rule==self.ceiling)==(self.reducible==0)
    def solve(self,group,h):
        if not h or not group:return 0,0
        k=(group,h)
        if k in self.open:return self.open[k]
        if group not in self.open:
            possible=[]
            for c in range(6):
                d={}
                for a in range(11):
                    true=tuple(i for i in group if self.v[i][c][a])
                    false=tuple(i for i in group if not self.v[i][c][a])
                    if true not in d:
                        d[true]=sum(self.m[i][c] for i in true),-a,true,false
                possible.append(list(d.values()))
            self.open[group]=possible
        totals=[0,0];select=[];s=6**(h-1)
        for options in self.open[group]:
            greedy=max(t[0] for t in options)
            best=(-1,-1,0);v=-1
            for now,a,hit,miss in options:
                win=self.solve(hit,h-1)
                lose=self.solve(miss,h-1)
                total=now*s+win[0]+lose[0]
                best=max(best,(total,now,a))
                if now==greedy:v=max(v,greedy*s+win[1]+lose[1])
            totals[0]+=best[0];totals[1]+=v;select.append(-best[2])
        self.decision[k]=select
        self.open[k]=tuple(totals)
        return self.open[k]
    def update(self,b,c,a,k):
        new=tuple(i for i in b if self.v[i][c][a]==k)
        if new:return new
        new=tuple(i for i in self.start if self.v[i][c][a]==k)
        return new if new else self.start
    def forward(self,n=24,work='full',environment='constant',noise=(0,1)):
        # Absolute likelihoods. Uniform hidden identity before the first random trial.
        D=self.decision;start=self.start;r=self.r
        rho,eps=noise
        f=Counter({(i,start):1 for i in start})
        src=r;earned=0;rows=[]
        for step in range(n):
            if step>0 and (environment=='fresh' or step==12 and environment in ('redraw','reverse')):
                w=Counter()
                if environment=='reverse':
                    for (i,b),mass in f.items():w[r-i-1,b]+=mass
                else:
                    by=Counter()
                    for (i,b),mass in f.items():by[b]+=mass
                    w.update({(j,b):mass for b,mass in by.items() for j in start})
                    earned*=r;src*=r
                f=w
            h=n-step;inc=0;arr=Counter();resets=0
            if work=='clear' and step<12:h=12-step
            for (t,b0),count in f.items():
                b=start if (work=='clear' and step==12) or work=='none' else b0
                if work=='none':h=1
                if (b,h) not in D:self.solve(b,h)
                for c,a in enumerate(D[b,h]):
                    k=self.v[t][c][a]
                    if k:inc+=count*self.m[t][c]
                    if work=='none' or (work=='frozen' and step>=12):
                        arr[t,b]+=count*eps;continue
                    for x,w in ((k,eps-rho),(not k,rho)):
                        if w:
                            before=start if work=='last' else b
                            nxt=self.update(before,c,a,x)
                            if not set(nxt).issubset(before) or not all(self.v[i][c][a]==x for i in nxt):resets+=count*w
                            arr[t,nxt]+=count*w
            src*=6*eps
            earned=(earned*6+inc)*eps
            assert sum(arr.values())==src
            rows.append((inc*eps,src,earned,resets))
            f=arr
        return rows
    def check(self,h=24):
        ideal=[]
        for t in (1,2,6,12,h):
            a,g=self.solve(self.start,t)
            cur=self.forward(t)
            inc,den,sum0,_=cur[-1]
            assert a==sum0 and den==self.r*6**t
            assert self.ceiling*t*6**(t-1)>=a>=g>=self.rule*t*6**(t-1)
            if self.chain==6:assert a==self.ceiling*t*6**(t-1)
            ideal.append(dict(trials=t,den=t*den,rule=self.rule*t*6**(t-1),ideal=self.ceiling*t*6**(t-1),greedy=g,learn=a))
        return ideal
def tasks():
    for mode,number in [('allocation',11),('length',15),('grip',165),('power',165),('calibration',165)]:
        for value in ('success','mass'):
            for j in range(number):yield mode,value,j
def transport():
    for mode in ('constant','redraw','reverse','fresh'):
        for rule in ('full','last','none','frozen','clear'):
            yield mode,rule,(0,1)
    for error in ((1,100),(1,20),(1,10),(1,5),(1,2)):
        for rule in ('full','last','none','frozen','clear'):yield 'constant',rule,error
def compare(z):
    mode,value,j=z
    a=Act(*gather(mode,j,value))
    reference=a.check()
    records=[];track=[]
    if mode=='calibration' and value=='success':
        for env,work,err in transport():
            data=a.forward(24,work,env,err)
            track.append(data)
            num=data[-1][2];den=24*data[-1][1]
            records.append(dict(index=j,scenario=env,work=work,err=str(F(*err)),mean=num/den,num=num,den=den,
                     tail=(num/data[-1][1]-data[11][2]/data[11][1])/12))
    return (mode,value,j,reference,a.chain,a.reducible,records,track)
def run():
    start=perf_counter();BASE.mkdir(exist_ok=True,parents=True)
    results=[];tallies=[];allrows=[];history=None
    with ProcessPoolExecutor(max_workers=int(os.environ.get('APEX_JOBS',6))) as pool:
        for k,q in enumerate(pool.map(compare,tasks(),chunksize=1)):
            mode,value,j,reference,nested,missing,records,track=q
            results.extend([dict(mode=mode,value=value,index=j,**r) for r in reference])
            tallies.append(dict(mode=mode,value=value,index=j,chain=nested,noncover=missing))
            allrows+=records
            if track:
                now=np.array(track,dtype=object)
                history=now if history is None else history+now
            if k<4 or k%100==99:print('checked',k+1,mode,value,round(perf_counter()-start,2),flush=True)
    panels=pd.read_csv(DIR/'learning.csv',dtype=str)
    panels=panels[(panels.rom=='60')&(panels.norm=='0')&(panels['shape']=='1')]
    for (m,v,h),a in pd.DataFrame(results).groupby(['mode','value','trials']):
        z=panels[(panels['mode']==m)&(panels.value==v)&(panels.trials==str(h))]
        assert len(z)==1
        for key in ('den','ideal','rule','greedy','learn'):
            x='sum_'+key if key!='den' else key
            assert int(z.iloc[0][x])==sum(int(u) for u in a[key]),(m,v,h,key)
    dump(BASE/'checks.csv',results);dump(BASE/'chain.csv',tallies);dump(BASE/'panels.csv',allrows)
    rows=[]
    for (env,rule,err),data in zip(transport(),history):
        for t,(k,d,a,r) in enumerate(data):
            rows.append(dict(scenario=env,work=rule,err=str(F(*err)),trial=t+1,reward=k/d,average=a/((t+1)*d),
                reset=r/d,num=k,den=d,cumulative=a,restarts=r))
    dump(BASE/'curves.csv',rows)
    a=pd.DataFrame(rows)
    summary=a.assign(window=(a.trial>12).astype('i4')).groupby(['scenario','work','err','window'],as_index=False)[['reward','reset']].mean()
    summary.to_csv(BASE/'transport.csv',index=False)
    print(summary[(summary.err=='0')&(summary.window==1)].pivot(index='scenario',columns='work',values='reward'))
    print(pd.DataFrame(tallies).groupby(['mode','value'])[['chain','noncover']].sum())
    put(BASE/'complete.json',dict(total=len(results),groups=len(tallies),transport=len(allrows),seconds=perf_counter()-start))
if __name__=='__main__':run()
