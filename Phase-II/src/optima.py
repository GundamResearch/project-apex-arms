"""CP1e. Sharp performance range when a stable-calibration optimum is transported."""
from relearn import gather,DIR,BASE,get,put,dump
from functools import lru_cache
from fractions import Fraction as F
from time import perf_counter
from collections import Counter
import pandas as pd
import numpy as np
import os
from concurrent.futures import ProcessPoolExecutor
def sum2(arr):
    items=list(arr)
    return tuple(map(sum,zip(*items)))
def extrema(arr):
    cols=list(zip(*arr))
    return tuple((min if i%2==0 else max)(z) for i,z in enumerate(cols))
def envelope(j,n=24,return_solver=False):
    assert n%2==0
    x,m=gather('calibration',j,'success')
    r,q,turns=x.shape;assert (r,q,turns)==(5,6,11)
    start=(1<<r)-1;mid=n//2
    outcome=[[sum(1<<i for i in range(r) if x[i,c,a]) for a in range(turns)] for c in range(q)]
    pairs=[tuple(sorted(set(z))) for z in outcome]
    power=[q**h for h in range(n+1)];wide=[(q*r)**h for h in range(n+1)]
    reverse=[sum(1<<(r-1-i) for i in range(r) if b&(1<<i)) for b in range(1<<r)]
    action={}
    @lru_cache(None)
    def stable(b,h):
        if not h or not b:return 0
        v=0
        for c,opts in enumerate(pairs):
            values=[(k,(b&k).bit_count()*power[h-1]+stable(b&k,h-1)+stable(b&~k,h-1)) for k in opts]
            top=max(s for _,s in values)
            action[b,h,c]=tuple(k for k,s in values if s==top)
            v+=top
        return v
    def allow(b,h,c):
        if not b:return pairs[c]
        if (b,h,c) not in action:stable(b,h)
        return action[b,h,c]
    @lru_cache(None)
    def future(b,u,h):
        if not h or not u:return 0,0,0,0
        def option(k):
            yes=u&k;no=u&~k
            inc=yes.bit_count()*power[h-1]
            a=future(b&k,yes,h-1);d=future(b&~k,no,h-1)
            return inc,inc,inc+a[2]+d[2],inc+a[3]+d[3]
        return sum2(extrema(option(k) for k in allow(b,h,c)) for c in range(q))
    @lru_cache(None)
    def before(b,h,mode):
        if not b:return 0,0,0,0
        if h==mid:
            u=dict(reverse=reverse[b],redraw=start,constant=b)[mode]
            w=b.bit_count() if mode=='redraw' else 1
            return tuple(w*z for z in future(b,u,h))
        def tryit(k):return sum2((before(b&k,h-1,mode),before(b&~k,h-1,mode)))
        return sum2(extrema(tryit(k) for k in allow(b,h,c)) for c in range(q))
    @lru_cache(None)
    def iid(b,h):
        if not h:return 0,0
        def trial(k):
            x=iid(b&k,h-1);y=iid(b&~k,h-1)
            w=k.bit_count()
            return tuple(w*(wide[h-1]+x[i])+(r-w)*y[i] for i in range(2))
        return sum2(extrema(trial(k) for k in allow(b,h,c)) for c in range(q))
    value=stable(start,n)
    if return_solver:return stable,allow,outcome,value
    baseline=sum(max(k.bit_count() for k in z) for z in pairs)
    ceiling=sum(int(np.any(x[:,c],axis=1).sum()) for c in range(q))
    def report(mode,which,z,den):
        lo,hi=z
        assert 0<=lo<=hi<=den and hi*q*r<=ceiling*den
        return dict(index=j,scenario=mode,window=which,baseline=baseline/(r*q),oracle=ceiling/(r*q),
                  minimum=lo/den,maximum=hi/den,lo=lo,hi=hi,den=den,num=baseline,post=ceiling,
                  best=value,total=n*r*power[n])
    rows=[]
    z=iid(start,n)
    assert z[1]*q*r<=baseline*n*wide[n]
    rows.append(report('fresh','life',z,n*wide[n]))
    for scenario in ['constant','redraw','reverse']:
        t=before(start,n,scenario)
        full=r*power[n]*(r if scenario=='redraw' else 1)
        rows.append(report(scenario,'first',t[:2],full))
        rows.append(report(scenario,'tail',t[2:],mid*full))
    return rows
def run(n=24,write=True):
    t=perf_counter()
    if n==24:
        with ProcessPoolExecutor(max_workers=int(os.environ.get('APEX_JOBS',4))) as pool:z=list(pool.map(envelope,range(165)))
    else:z=[envelope(j,n) for j in range(165)]
    results=sum(z,[])
    totals=[]
    for group in zip(*z):
        a=group[0];mode,window=a['scenario'],a['window']
        assert all((v['scenario'],v['window'])==(mode,window) for v in group)
        s={k:sum(v[k] for v in group) for k in ['lo','hi','den','num','post','best','total']}
        assert s['num']==2515 and s['post']==2736
        totals.append(dict(scenario=mode,window=window,**s,baseline=s['num']/4950,ideal=s['post']/4950,stable=s['best']/s['total'],
                    minimum=s['lo']/s['den'],maximum=s['hi']/s['den'],strict_below=sum(v['hi']*30<v['num']*v['den'] for v in group)))
    df=pd.DataFrame(totals)
    print(df[['scenario','window','minimum','maximum','baseline','stable','ideal','strict_below']].round(6).to_string(index=False),flush=True)
    if n==24:
        aft=pd.read_csv(BASE/'curves.csv',dtype={'num':str,'den':str,'cumulative':str})
        loop=aft[(aft.work=='full')&(aft.err=='0')]
        for v in totals:
            y=loop[loop.scenario==v['scenario']].reset_index(drop=True)
            assert F(v['best'],v['total'])==F(int(loop[loop.scenario=='constant'].iloc[-1].cumulative),n*int(loop[loop.scenario=='constant'].iloc[-1].den))
            def ratio(k):return F(int(y.iloc[k].num),int(y.iloc[k].den))
            if v['window']=='first':x=ratio(12)
            elif v['window']=='tail':x=sum(ratio(i) for i in range(12,24))/12
            else:x=sum(ratio(i) for i in range(24))/24
            assert F(v['lo'],v['den'])<=x<=F(v['hi'],v['den'])
            v['fixed_tie']=float(x)
        if write:
            dump(BASE/'range.csv',totals)
            dump(BASE/'compatible.csv',results)
            put(BASE/'optima.json',dict(seconds=perf_counter()-t,rows=len(results)))
    return df
if __name__=='__main__':run()
