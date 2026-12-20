"""BG3. Equal-budget reaction tuning with held-out policies, arms and climate."""
from choice_grid import *
from pathlib import Path
import itertools
ALT=ECO/'training'
TRAIN_SEED=12112193;TEST_SEED=925160023
INVEST=np.array([(0.,0.),(.24,.5),(.08,.15),(.08,.95),(.3,.15),(.3,.95),(.6,.60),(.92,.95)])
POLICY=np.vstack([2*qmc.Sobol(3,seed=71402).random_base2(7)-1,np.array(list(itertools.product([-1.,0.,1.],repeat=3)))])*[1.25,1.,1.]
STEPS=[24,64]
def conditions(seed,power,which):
    rows=[]
    for i,v in enumerate(qmc.Sobol(14,seed=seed).random_base2(power)):
        a=H0.copy();c=H1.copy()
        a[0]=np.log(.45+1.25*v[0]);c[0]=np.log(2.+5.2*v[1])
        a[1:4]=[.1,.25,.24]+v[2:5]*[.45,.45,.53];c[1:4]=[.2,.15,.18]+v[5:8]*[.54,.56,.55]
        age=int(v[8]*264);k=int(v[9]*8);e=scene(which)[age,k]
        p=pars(gap=1.4+.85*v[10],fmr=v[11],days=1.8+1.4*v[12],oppose=.68+.7*v[13],social=0.)
        rows.append((a,c,e,p))
    return rows
def control(p0,k,action):
    _,s,f,u=BRANCHES[k]
    p=p0.copy()
    for n,a in dict(predictable=s,flip=f,contrast=u,learning=float(action!='off'),mindcost=float(action!='free'),fake=float(action=='yoked')).items():
        p[PARAM.index(n)]=a
    return p
def inherited(j,b):
    g=G0.copy();g[19:21]=INVEST[j];g[21:24]=POLICY[b]
    return g
def files(name,n,k):
    f=ALT/f'{name}_{n:02d}_{k}.npz'
    return f,f.with_suffix('.json')
def read(name,n,k):
    f,m=files(name,n,k);d=get(m);assert sha(f)==d['sha']
    return np.load(f)['values'],d
def train(r,k):
    n=r.turns;f,m=files('train',n,k)
    if f.exists() and m.exists():return read('train',n,k)[1]
    ts=perf_counter();gpu_s=0.
    controls=list(itertools.product(range(len(INVEST)),range(len(POLICY))))
    designs=np.stack([inherited(j,p) for j,p in controls])
    values=[]
    for i,(a,b,e,p) in enumerate(conditions(TRAIN_SEED,5,'historic')):
        pars0=control(p,k,'active')
        rows=[(g,np.r_[a,b],e,pars0,keys(TRAIN_SEED*10000+i)) for g in designs]
        t=perf_counter();x=r.trial(rows,1024,aggregate=True)[0];gpu_s+=perf_counter()-t
        values.append(x.reshape(len(INVEST),len(POLICY),-1))
    y=np.stack(values)
    z=y[...,-1].mean(0);winners=z.argmax(axis=1);choice=int(np.argmax(z.max(axis=1)[1:])+1)
    with f.with_suffix('.tmp').open('wb') as q:np.savez_compressed(q,values=y[...,[31,15,5,6,1,2,3]],policies=POLICY,invest=INVEST)
    f.with_suffix('.tmp').replace(f)
    log=dict(phase='train',steps=n,regime=k,sha=sha(f),iterations=32*len(designs)*1024,
        winners=winners.tolist(),nonzero=choice,train=z.max(1).tolist(),total_s=perf_counter()-ts,compute_s=gpu_s)
    put(m,log)
    print('fit',n,k,choice,round(log['total_s'],2),flush=True)
    return log
def examine(r,k,which):
    n=r.turns;f,m=files(which,n,k)
    if f.exists() and m.exists():return read(which,n,k)[1]
    ts=perf_counter();gpu_s=0.
    v=read('train',n,k)[1];b=v['nonzero']
    # All choices below use training metadata only.
    u=[(j,v['winners'][j],'active') for j in range(len(INVEST))]
    u.extend([(b,v['winners'][b],tag) for tag in ['off','yoked','free']])
    u.append((b,v['winners'][0],'active'))
    u.append((0,v['winners'][b],'active'))
    env=conditions(TEST_SEED,7,which)
    block=8;per=4096
    values=[]
    for i in range(0,len(env),4):
        rows=[]
        for s in range(i,i+4):
            a,t,e,p=env[s]
            for rep in range(block):
                key=keys(TEST_SEED*100000+s*100+rep)
                for j,q,act in u:rows.append((inherited(j,q),np.r_[a,t],e,control(p,k,act),key))
        st=perf_counter()
        x=r.trial(rows,per,aggregate=True)[0];gpu_s+=perf_counter()-st
        values.append(x.reshape(4,block,len(u),-1))
    y=np.concatenate(values)
    assert np.all(np.isfinite(y))
    with f.with_suffix('.tmp').open('wb') as q:np.savez_compressed(q,values=y)
    f.with_suffix('.tmp').replace(f)
    log=dict(phase=which,steps=n,regime=k,sha=sha(f),training_sha=v['sha'],iterations=128*block*per*len(u),per=per,block=block,
        selected=b,case=r.case,policies=u,total_s=perf_counter()-ts,compute_s=gpu_s)
    put(m,log)
    print(which,n,k,round(log['total_s'],2),flush=True)
    return log
def run():
    ALT.mkdir(exist_ok=True,parents=True)
    rows=[]
    with Meter(.6) as log:
        for phase,arm in [('train','trunk'),('historic','trunk'),('mixed','offset')]:
            for n in STEPS:
                r=Assay(arm,n,False)
                for k in range(len(BRANCHES)):
                    log.active=f'{phase}_{n}_{k}'
                    rows.append(train(r,k) if phase=='train' else examine(r,k,phase))
                    if log.records:dump(ALT/('device_'+log.stamp.replace(':','-')+'.csv'),log.records)
                del r
    put(ALT/'hardware.json',dict(model=model(),monitor=log.stats(),lives=sum(v['iterations'] for v in rows),decisions=sum(v['iterations']*v['steps'] for v in rows)))
if __name__=='__main__':run()