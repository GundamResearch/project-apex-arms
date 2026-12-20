"""Independent CUDA batches for permanent shifts and genuinely reversed schedules.
Run 'calibrate' before the 'pulse' pass. Precomputed forecasts saved to disk.
"""
from forecast import *
from gpu import Batch,pack
from io_apex import *
from scipy.special import logit
TR=('x','h','z','pop')
WORLDS=64
SEEDS_B=[8345411+197*j for j in range(8)]
def draw(i):return envelope(3,SEEDS_B[i])
def readout(ms,mat,n):
    # Input b,cond,state. Each b includes all five contexts.
    out=[]
    for m,a in zip(ms,np.split(mat,len(ms))):
        a=a[...,:m.N]
        count=a.sum(-1)
        out.append(np.stack([(a@d)/count for d in (m.x,m.h,m.z)]+[np.log(count)],axis=-1))
    return np.concatenate(out)
def batch(w,food,task,box=COARSE,fs=POINTS,lengths=LENGTHS,H=HORIZONS,amp=AMPLITUDES,starts=STARTS,eps=EPSILON):
    assert task in ('calibrate','pulse')
    ms=[Population(ww,box,food) for ww in w]
    batch=Batch(ms,True)
    def schedule(u):
        return np.concatenate([supply_array(m,fs,float(u)) for m in ms])
    init=np.repeat(pack([m.initial() for m in ms]),len(fs),axis=0)
    teacher=np.repeat(np.arange(len(ms),dtype=np.int32),len(fs))
    n=len(init)
    batch.init(init,np.repeat(schedule(0.)[:,None,:],max(starts),axis=1),teacher)
    last=0
    startmat=[]
    for t in starts:
        batch.execute(24,last,t)
        startmat.append(batch.output())
        last=t
    A=len(amp)
    first=np.stack(startmat,1)
    records=[]
    for L in lengths:
        small=step_plan(L,H,eps,amp)
        if task=='calibrate':u=np.r_[small[:6],small[:6]/eps]
        else:u=small[6:]
        nseries=len(u)
        points,ind=np.unique(u.ravel(),return_inverse=True)
        tables=np.stack([schedule(v) for v in points],axis=1)
        inputs=tables[:,ind.reshape(u.shape)]
        inputs=np.repeat(inputs,len(starts),axis=0)
        inputs=inputs.reshape(-1,len(u[0]),ms[0].G)
        g=np.repeat(teacher,nseries*len(starts))
        v=np.repeat(first.reshape(len(g)//nseries,-1),nseries,axis=0)
        batch.init(v,inputs,g)
        takes=np.add.outer([0,L,2*L],H)
        times=np.unique(takes)
        if task=='pulse':times=takes[-1]
        last=0
        states={}
        for t in times:
            batch.execute(24,last,t)
            a=batch.output()
            states[t]=readout(ms,a,n).reshape(n,len(starts),nseries,len(TR))
            last=t
        for lag in H:
            target=2*L+lag
            y=states[target]
            if task=='calibrate':
                def delta(y,i,j):return y[:,:,i+j]-y[:,:,i+j+3]
                def rule(offset,scale):
                    static=(-delta(y,offset,0)+2*delta(states[lag+L],offset,0)-delta(states[lag],offset,0))/scale
                    onset=(-delta(y,offset,0)+2*delta(y,offset,1)-delta(y,offset,2))/scale
                    return static,onset
                static,onset=rule(0,eps);fixed,secant=rule(6,1.)
            for j,att in enumerate(amp):
                if task=='calibrate':
                    estim={'static':static*att,'onset':onset*att,'fixed':fixed*att,'secant':secant*att}
                else:estim={'obs':y[:,:,j]-y[:,:,j+A]}
                columns={key+'_'+label:arr[...,k] for key,arr in estim.items() for k,label in enumerate(TR)}
                for i in range(n):
                    for r,pre in enumerate(starts):
                        records.append(dict(world=i//len(fs),f=fs[i%len(fs)],pre=pre,length=L,h=lag,amp=att,**{k:a[i,r] for k,a in columns.items()}))
    return pd.DataFrame(records)
def pass_through(folder,task,styles=('ends','log'),draw=draw,n=8):
    folder.mkdir(exist_ok=True,parents=True)
    start=time.perf_counter()
    for j in range(n):
        worldset=draw(j)
        for style in styles:
            stem=folder/f'{task}_{style}_{j}'
            meta=stem.with_suffix('.json');output=stem.with_suffix('.csv.gz')
            if meta.exists() and output.exists() and sha(output)==get(meta)['sha256']:continue
            if task=='pulse':
                ref=folder/f'calibrate_{style}_{j}'
                assert get(ref.with_suffix('.json'))['sha256']==sha(ref.with_suffix('.csv.gz'))
            t=time.perf_counter()
            df=batch(worldset,designs()[style],task)
            df.insert(0,'block',j);df.insert(1,'spectrum',style)
            df.to_csv(output,index=False,compression={'method':'gzip','mtime':0,'compresslevel':4})
            cycles=max(STARTS)+sum((2*L+max(HORIZONS))*len(STARTS)*(12 if task=='calibrate' else 8) for L in LENGTHS)
            info=dict(task=task,block=j,spectrum=style,worlds=len(worldset),opportunities=len(POINTS),cycle_total=cycles*len(worldset)*len(POINTS),sha256=sha(output),seconds=time.perf_counter()-t,completed=utc())
            put(meta,info)
            print(task,j,style,len(df),round(time.perf_counter()-start,2),flush=True)
        dump(folder/f'worlds_{j}.csv',record(worldset,j))
def combine(folder,styles=('ends','log'),n=8):
    cols=['block','spectrum','world','f','pre','length','h','amp']
    results=[]
    for j in range(n):
        for style in styles:
            a=[]
            for task in ('calibrate','pulse'):
                stem=folder/f'{task}_{style}_{j}'
                assert sha(stem.with_suffix('.csv.gz'))==get(stem.with_suffix('.json'))['sha256']
                a.append(pd.read_csv(stem.with_suffix('.csv.gz')))
            z=a[0].merge(a[1],on=cols,validate='one_to_one',how='outer')
            assert not z.isna().any().any()
            results.append(z)
    return pd.concat(results,ignore_index=True)
def portable_comparison():
    w=choose(3,741216)
    old=pd.read_csv(OUT/'timing_pilot'/'paired.csv')
    for style in ('ends','log'):
        t=old[(old.world==0)&(old.spectrum==style)]
        for label in ('calibrate','pulse'):
            x=batch(w[:1],designs()[style],label)
            cols=['world','f','pre','length','h','amp']
            common=sorted((set(t.columns)&set(x.columns))-set(cols))
            q=x.set_index(cols)[common].sort_index()
            s=t.set_index(cols)[common].sort_index()
            assert q.index.equals(s.index)
            error=(q-s).abs().max().max()
            print(label,style,len(q),error,flush=True)
            assert error<1.e-7
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['check','calibrate','pulse','summary'])
    opt=p.parse_args()
    folder=OUT/'timing'
    if opt.action=='check':portable_comparison()
    elif opt.action=='summary':
        v=combine(folder)
        print(report(v,minimum=.01).round(3).to_string(index=False))
    else:pass_through(folder,opt.action)
