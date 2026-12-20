"""Binary histories with exact equal autocorrelations and local pattern counts.
All schedules can be generated without running the population model.
"""
import itertools as it
from collections import defaultdict
import time,sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import pandas as pd
from individual import *
from design import designs,envelope
from turnover import schedule
R=OUT/'twins'
def swap(x):return x.translate(str.maketrans("sL","Ls"))
def sign(v):return np.array([1 if c=='L' else -1 for c in v],dtype=np.int64)
def relatives(a,b):
    return any(b in t+t for t in [a,a[::-1],swap(a),swap(a[::-1])])
def windows(a,p):return sorted(a[i:i+p] for i in range(len(a)-p+1))
def runs(a):return sorted((i,len(list(g))) for i,g in it.groupby(a))
def comparisons(a,b):
    n=len(a)
    assert n==len(b) and len(a)%2==0
    u,v=sign(a),sign(b)
    assert u.sum()==v.sum()==0
    assert not relatives(a,b)
    assert np.array_equal(np.correlate(u,u,mode='full'),np.correlate(v,v,mode='full'))
    assert runs(a)==runs(b)
    where=np.flatnonzero(u!=v)
    edge=min(where[0],n-1-where[-1])
    match=min(i for i in range(1,n+1) if windows(a,i)!=windows(b,i))-1
    assert edge>=2 and match>=3
    return dict(a=a,b=b,n=n,common=int(edge),local=match,different=len(where),
        slope_a=int(u@np.arange(n)),slope_b=int(v@np.arange(n)),same_trend=bool(u@np.arange(n)==v@np.arange(n)))
def small_space(n=18):
    # Fix first symbol to s, then add sign complements explicitly.
    groups=defaultdict(list)
    for c in it.combinations(range(1,n),n//2):
        x=sum(1<<k for k in c)
        a=''.join('L' if j in c else 's' for j in range(n))
        # The lag-n+1 endpoint product fixes the last symbol given the first.
        key=tuple(((x^(x>>j))&((1<<(n-j))-1)).bit_count() for j in range(1,n))
        for b in groups[key]:
            if a[:2]!=b[:2] or a[-2:]!=b[-2:] or relatives(a,b) or runs(a)!=runs(b):continue
            yield tuple(sorted((a,b)))
        groups[key].append(a)
def expand(pattern,blocks):return ''.join(pattern if c=='+' else swap(pattern) for c in blocks)
def make_cases():
    rows=[]
    short=sorted(set(small_space()))
    assert len(short)==6
    for a,b in short:
        for t,u in [(a,b),(swap(a),swap(b))]:rows.append(dict(family='short',**comparisons(t,u)))
    for sub in ['ssLLLs','LLsssL','sLsLLs','LsLssL']:
        for y in ('++-+--+','++--+-+','+-+---+'):
            a,b=expand(sub,y),expand(sub,y[::-1])
            if relatives(a,b):continue
            q=comparisons(a,b)
            assert q['same_trend'] and q['local']>=7
            rows.append(dict(family='blocks',**q))
    return rows
@lru_cache(maxsize=1)
def pairs():
    return pd.read_csv(R/'schedules.csv').to_dict('records')
@lru_cache(maxsize=1)
def engine(w,style,shape):
    return Individuals(w,designs()[style],shape)
def config(w,style,key,f,level,duration,shape,recovery=160):
    sim=engine(w,style,shape)
    h=pairs()[key]
    pre,p,q=schedule(sim,f=f,length=duration,amp=level,h=recovery)
    opts={'L':p[:duration],'s':q[:duration]}
    def table(s):return np.concatenate([*(opts[c] for c in s),p[2*duration:]])
    a=table(h['a']);b=table(h['b'])
    np.testing.assert_array_equal(np.sort(a,axis=0),np.sort(b,axis=0))
    # Branch at the actual first difference. No assessment outcome used.
    fork=next(i for i,(x,y) in enumerate(zip(h['a'],h['b'])) if x!=y)*duration
    np.testing.assert_array_equal(a[:fork],b[:fork])
    return sim,np.concatenate([pre,a[:fork]]),a[fork:],b[fork:],fork
def one(task,root,token,n,shape=(33,17,17)):
    sim,p,a,b,fork=config(task['world'],task['style'],task['id'],task['f'],task['level'],task['duration'],shape)
    m=MODELS[task['method']];scale=task.get('scale',100)
    rows=[]
    sample=[len(a)-160,len(a)]
    for i in range(n):
        seed=lambda j:make_seed(root,*token,i,j)
        pop=sim.initial(scale,seed(0))
        q=sim.travel(pop,p,[len(p)],scale,seed(1),m)
        turns=len(p) if q.extinct<0 else q.extinct
        work=q.work
        v=[len(q.end.bodies),q.extinct]
        for j,z in enumerate([a,b]):
            u=sim.travel(q.end,z,sample,scale,seed(2+j),m)
            turns+=len(z) if u.extinct<0 else u.extinct
            work+=u.work
            v.extend([u.extinct,u.min_N])
            for line in u.obs:v.extend(line[[0,1,2,3,4,6,9]])
        rows.append([turns,work,*v])
    return np.array(rows),fork
KEYS=['steps','work','N0','before']+[f'{k}_{lab}' for k in ('a','b') for lab in ['loss','min']+[f'{name}_{t}' for t in ('end','post') for name in ['N','x','sd','h','z','ratio','edge']]]
def evaluate(x):
    d=pd.DataFrame(x,columns=KEYS)
    surviveA=d.a_loss<0;surviveB=d.b_loss<0
    hi=surviveA & surviveB
    gap=surviveA.astype(float)-surviveB.astype(float)
    return dict(n=len(x),eligible=int((d.N0>0).sum()),a=int(surviveA.sum()),b=int(surviveB.sum()),both=int(hi.sum()),
        survival=gap.mean(),se=gap.sem(),gap_end=(d.a_x_end-d.b_x_end).mean(),gap_post=(d.a_x_post-d.b_x_post).mean(),
        updates=int(d.steps.sum()),work=int(d.work.sum()))
PILOTSEED=69722166
def development():
    for v,q in enumerate(pairs()):
        for f in (.735,.80):
            for d in (18,43):
                for m in ('clone','midparent'):
                    yield dict(world=BASELINE,id=v,style='ends',f=f,level=1.,duration=d,method=m)
def pilot_job(spec):
    idx,case=spec
    path=R/'pilot'/f'run_{idx:03d}.npz'
    if path.exists():return
    x,k=one(case,PILOTSEED,(idx,),64)
    with path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,r=x,prefix=k)
    path.with_suffix('.tmp').replace(path)
def pilot():
    R.mkdir(exist_ok=True,parents=True)
    (R/'pilot').mkdir(exist_ok=True)
    dump(R/'schedules.csv',make_cases())
    put(R/'pilot.json',dict(seed=PILOTSEED,columns=KEYS,n=64))
    lib(has_simd())
    t=time.perf_counter()
    jobs=list(enumerate(development()))
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',8))) as pool:
        for i,v in enumerate(pool.map(pilot_job,jobs)):
            if i%10==0 or i+1==len(jobs):print(i+1,len(jobs),round(time.perf_counter()-t,2),flush=True)
    cases=[]
    for i,j in jobs:
        obj=np.load(R/'pilot'/f'run_{i:03d}.npz')
        rec={k:v for k,v in j.items() if k!='world'}
        cases.append(dict(**rec,**evaluate(obj['r'])))
    d=pd.DataFrame(cases)
    d.to_csv(R/'pilot_summary.csv',index=False)
    print(d.loc[d.survival.abs().sort_values().index[-10:],['id','method','f','duration','a','b','survival','se']])
if __name__=='__main__':pilot()