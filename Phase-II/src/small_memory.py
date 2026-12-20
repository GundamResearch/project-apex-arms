"""CP1i. Five mutable bits. All code tables and environment transitions explicit."""
from experience import *
from moments import cpu,gpu,ptr,ct
from device_log import cp,Meter,model
from near_control import actions
import pandas as pd
from pathlib import Path
SM=CP/'forward/restricted'
MODES=('none','keep','last','warn','restart')
ENV={'constant':(0,0.,0.),'iid':(0,0.,1.),'redraw':(1,0.,0.),'reverse':(2,0.,0.),
     'noise_01':(0,.01,0.),'noise_05':(0,.05,0.),'noise_10':(0,.1,0.),'noise_20':(0,.2,0.),
     'switch_05':(0,0.,.05),'switch_10':(0,0.,.10),'switch_25':(0,0.,.25),'switch_50':(0,0.,.5)}
def tradeoffs():
    z=sorted({F(0)}|{F(i,j) for i in range(1,6) for j in range(1,6)})
    return sorted(z+[(a+b)/2 for a,b in zip(z,z[1:])]+[F(6)])
def choose(m,w):
    # Vectorised action selection with a fixed total ordering. m[build, cue, tilt].
    x=np.array([q.bit_count() for q in range(32)],np.int32)
    local=np.arange(32,dtype=np.uint8)[None,:,None,None]
    poss=x[m[:,None]&local];base=x[m[:,None]]
    n=m.shape[-1];assert n%2 and n<255
    k=np.arange(n)
    score=(poss*w.denominator+base*w.numerator)*6+base
    rank=score*n*n-abs(k-(n//2))*n-k
    return np.argmax(rank,axis=-1).astype('u1')
def panel(m,env,weights):
    rules=np.concatenate([choose(m,w) for w in weights],axis=0)
    combos=[];groups=[];facts=[]
    for i,w in enumerate(weights):
        for method in MODES:
            if w and method=='none':continue
            for key in env:
                s,e,r=env[key]
                for rig in range(len(m)):
                    combos.append((len(m)*i+rig,rig,MODES.index(method),s,m.shape[2]))
                    facts.append((e,r))
                groups.append((str(w),method,key))
    return [rules,np.asarray(combos,'i4'),np.asarray(facts,'f8')],groups
def simulator(dev):
    source='\n'.join((ROOT/'src'/w).read_text() for w in ('types.h','small_memory.h'))
    if dev:return gpu(source,['small_run'])[0]
    f=cpu(source).small_run;f.restype=None
    return f
def execute(kernel,dev,payload,actual,table):
    def run():
        weights,codes,facts=payload;xp=cp if dev else np
        arrays=[xp.asarray(v,order='C') for v in (weights,table,actual,codes,facts)]
        n=len(codes);out=xp.empty((n,24,4),'f8')
        if dev:
            kernel(((n+63)//64,),(64,),(*arrays,out,np.int32(n)))
            return out.get()
        kernel(*(ptr(v) for v in arrays),ptr(out),ct.c_int(n))
        return out
    t=perf_counter()
    out=run()
    return out,perf_counter()-t
def scalar(table,actual,mode,weight,setting):
    def pick(b,c):
        scores=[]
        for a,w in enumerate(table[c]):
            t=int(w);p=t.bit_count()
            scores.append(((b&t).bit_count()+p*weight,p,-abs(a-len(table[c])//2),-a))
        return -max(scores)[-1]
    history=Counter({(k,31):F(1,5) for k in range(5)})
    scenario,noise,hazard=setting
    hz=F(str(hazard));e=F(str(noise))
    choices={};rows=[]
    for t in range(24):
        if t:
            p=F(1) if scenario==1 and t==12 else hz
            if p:
                old=history;history=Counter()
                for (k,b),q in old.items():
                    history[k,b]+=q*(1-p)
                    for w in range(5):history[w,b]+=q*p/5
            elif scenario==2 and t==12:history=Counter({(4-i,b):q for (i,b),q in history.items()})
        local=Counter();score=F(0)
        for (i,b),q in history.items():
            if not q:continue
            for c in range(6):
                if (b,c) not in choices:choices[b,c]=pick(b,c)
                a=choices[b,c]
                real=int(actual[c,a])>>i&1
                score+=q*real/6
                for yes,prob in [(real,1-e),(1-real,e)]:
                    if not prob:continue
                    now=sum(1<<u for u in range(5) if (int(table[c,a])>>u&1)==yes)
                    y=now&b
                    if mode=='none':y=31
                    elif mode=='last':y=now
                    elif mode=='warn' and b!=31:y=b if y else 0
                    elif mode=='restart' and not y:y=now or 31
                    local[i,y]+=q*prob/6
        assert sum(history.values())==sum(local.values())==1
        rows.append([float(score),1.,float(sum(q for (i,b),q in history.items() if not b)),
                   float(sum(q for (i,b),q in history.items() if b not in (0,31)))])
        history=local
    return np.asarray(rows)
def evaluate(table,actual,path,weights,env,inspect=0):
    path.mkdir(exist_ok=True,parents=True)
    t=perf_counter();payload,groups=panel(table,env,weights)
    ck=simulator(False);gk=simulator(True)
    print('design',len(groups),len(payload[1]),payload[0].shape,round(perf_counter()-t,2),flush=True)
    with Meter(.25) as log:
        log.active='cuda';a,tg=execute(gk,True,payload,actual,table)
        log.active='host';b,tc=execute(ck,False,payload,actual,table)
    err=abs(a-b).max()
    assert err<1e-12 and abs(b[:,:,1]-1).max()<1e-12
    c=b.reshape(len(groups),len(table),24,4)
    scores=c[:,:,:,0].mean(2)
    if inspect:
        samples=[]
        rg=np.random.Generator(np.random.Philox(439118))
        picks=[(int(i),int(j)) for i,j in zip(rg.integers(len(groups),size=inspect),rg.integers(len(table),size=inspect))]
        for i,j in picks:
            w,method,key=groups[i]
            expected=scalar(table[j],actual[j],method,F(w),env[key])
            error=abs(expected-c[i,j]).max();assert error<1.e-12
            samples.append(dict(weight=w,method=method,key=key,rig=j,error=error))
        dump(path/'checked.csv',samples)
    d=c.mean(1)
    rows=[]
    for i,(w,method,key) in enumerate(groups):
        rows.append(dict(weight=w,method=method,scenario=key,success=d[i,:,0].mean(),post=d[i,12:,0].mean(),first=d[i,12,0],
                         alarm=d[i,-1,2],retained=d[i,-1,3]))
    np.savez_compressed(path/'outcomes.npz',prior=table,actual=actual,score=scores,trace=d,actions=payload[0])
    dump(path/'results.csv',rows)
    summary=pd.DataFrame(rows).pivot(index=['weight','method'],columns='scenario',values='success').reset_index()
    baseline=summary[summary.method=='none'].iloc[0]
    ref=pd.read_csv(CP/'forward/tradeoffs_24.csv').iloc[-1]
    summary['stable_loss']=ref.best_stable-summary.constant
    summary['fresh_loss']=ref.best_fresh-summary.iid
    summary['risk']=np.maximum(summary.stable_loss,summary.fresh_loss)
    if path==SM:
        assert abs(baseline.constant-ref.best_fresh)<1.e-12 and np.ptp(baseline[list(env)].astype(float))<1e-12
        assert summary.risk.min()>=ref.risk-1e-12
    if path==SM:
        summary=summary.sort_values(['risk','method','weight']).reset_index(drop=True)
    else:
        # Attribution to the original two-regime optima does not transport
        # across mechanical tables. Report changes from each own cue-only rule.
        summary=summary.drop(columns=['risk','stable_loss','fresh_loss'])
        summary['delta_constant']=summary.constant-baseline.constant
        summary['delta_iid']=summary.iid-baseline.iid
    print(summary.groupby('method',sort=False).first().to_string(),flush=True)
    summary.to_csv(path/'risks.csv',index=False)
    if log.records:dump(path/'device.csv',log.records)
    put(path/'stats.json',dict(rules=len(groups),laws=len(payload[1]),gpu=tg,cpu=tc,error=err,meter=log.stats(),
        weights=list(map(str,weights)),env=env,total=perf_counter()-t,device=model(),binary=sha(path/'outcomes.npz')))
    return summary
def main():
    m=np.ascontiguousarray([actions(j) for j in range(165)],dtype='u1')
    evaluate(m,m,SM,tradeoffs(),ENV,inspect=72)
if __name__=='__main__':main()
