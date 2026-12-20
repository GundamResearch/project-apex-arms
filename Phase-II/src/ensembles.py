"""Compute matched supply landscapes. CPU loading and all analysis need only NumPy/SciPy.
CUDA accelerates batches of uncoupled numerical worlds. Every scenario has a portable path.
"""
from io_apex import *
from population import *
from design import *
from panel import valley
import time,math
from scipy.special import logit
FGRID=np.round(np.arange(.10,.950001,.025),6)
LAGS=(0,4,12,24,40,64,80,120,160,240,320,480,600)
FIXED=(100,400,800,1200,1600)
def supply_array(model,f,amp):
    u=logit(np.asarray(f))-logit(model.w.heavy)+amp
    return np.stack([model.K(v) for v in u])
def schedules(model,f,amp=1.,treatment='shape'):
    mid=supply_array(model,f,0.)
    if treatment=='shape':
        high=supply_array(model,f,amp)
        low=supply_array(model,f,-amp)
    elif treatment=='amount':
        high,low=mid*np.exp(amp),mid*np.exp(-amp)
    else:raise ValueError(treatment)
    return np.stack([mid,low,high])
KEYS=('P','x','sd','h','z','kg','bite_N','turn','bend','move','h_edge','z_edge','x_edge','small','R','def','logmass_R')
def pack_summary(model,states):
    # states (F,N+G*D), local model-specific arrays
    nx,nh,nz=model.box.shape()
    w=states[:,:model.N].astype(float)
    R=states[:,model.N:].reshape(-1,model.G,model.n)
    t=R.sum(axis=(1,2))
    n=w.sum(1)
    if min(n.min(),t.min())<=0:raise ArithmeticError('density lost')
    w=w/n[:,None]
    m=w.reshape(-1,nx,nh,nz)
    a=m.sum((2,3));b=m.sum((1,3));c=m.sum((1,2))
    g=model.mass_grid
    x=a@g;sd=np.sqrt(np.sum(a*(g[None,:]-x[:,None])**2,axis=1))
    v=model.v
    summ=np.column_stack([n,x,sd,w@model.h,w@model.z,w@v['kg'],w@v['bite_N'],w@v['turn_rel'],w@v['bend_rel'],w@v['cot_J_kg_m'],b[:,0]+b[:,-1],c[:,0]+c[:,-1],a[:,0]+a[:,-1],a[:,g<np.log(.5)].sum(1),t,(R.sum(1)@model.d)/t,(R.sum(2)@np.log(model.masses))/t])
    if not np.isfinite(summ).all():raise ArithmeticError('nonfinite summaries')
    return np.column_stack([summ,a])
def unpack_summary(arr,k):
    return arr[...,KEYS.index(k)]
def gpu_panel(worlds,f=FGRID,food=Food(),box=COARSE,pre=100,L=70,amp=1.,treatment='shape',fixed=FIXED,lags=LAGS,wide=True,chunk=20,collect=None):
    """Return [world,series sample,F,stat]. Series order fixed, then late-large, then late-small."""
    from gpu import Batch,pack
    ms=[Population(w,box,food) for w in worlds]
    gpu=Batch(ms,wide)
    n=len(ms);j=len(f)
    # only ecological supply changes with f
    tables=np.stack([schedules(m,f,amp,treatment) for m in ms])
    groups=np.array([u for u in range(n) for _ in f],np.int32)
    table=tables.transpose(1,0,2,3).reshape(3,n*j,-1)
    base=pack([m.initial() for m in ms])
    arr=base[groups]
    def part(stage,conditions,durations,indices,p0):
        times=np.cumsum(np.r_[0,durations])
        assert times[-1]>=max(indices)
        inputs=np.repeat(table[conditions].transpose(1,0,2),durations,axis=1)
        gpu.init(p0,inputs,groups)
        series=[];last=0;beg=None
        for t in sorted(set(indices)|({pre} if stage=='fixed' else set())):
            gpu.execute(chunk,last,t)
            last=t
            curr=gpu.output()
            if stage=='fixed' and t==pre:beg=curr
            if t in indices:
                series.append(np.stack([pack_summary(m,curr[i*j:(i+1)*j]) for i,m in enumerate(ms)]))
            if collect:collect(stage,t,curr)
        return np.stack(series,axis=1),beg
    stat,initial=part('fixed',[0],[max(max(fixed),pre)],fixed,arr)
    cont=[2*L+lag for lag in lags]
    plus,_=part('late_large',[1,2,0],[L,L,max(lags)],cont,initial)
    minus,_=part('early_large',[2,1,0],[L,L,max(lags)],cont,initial)
    return np.concatenate([stat,plus,minus],axis=1),tables
def cpu_cell(world,f,food=Food(),box=COARSE,pre=100,L=70,amp=1.,treatment='shape',fixed=FIXED,lags=LAGS,implementation='avx'):
    m=Population(world,box,food)
    k=schedules(m,[f],amp,treatment)[:,0,:]
    result=[]
    if implementation!='numpy':
        from native import Native
        engine=Native(m,implementation=='avx')
    def part(cells,durations,indices,start=None,extra=None):
        seq=np.repeat(k[cells],durations,axis=0)
        keys=sorted(set(indices)|({extra} if extra is not None else set()))
        if implementation=='numpy':
            v=m.initial() if start is None else start.copy();states={}
            for i in range(len(seq)+1):
                if i in keys:states[i]=v
                if i<len(seq):v=m.step_K(*v,seq[i])
        else:states=engine.trace(seq,start,keys)[1]
        V=np.stack([np.r_[states[i].P,states[i].R.ravel()] for i in indices])
        result.extend(pack_summary(m,V))
        return states.get(extra)
    shared=part([0],[max(pre,max(fixed))],fixed,extra=pre)
    for d in [[1,2,0],[2,1,0]]:
        part(d,[L,L,max(lags)],[2*L+x for x in lags],shared)
    return np.stack(result)
def axes(box=COARSE,lags=LAGS,fixed=FIXED,f=FGRID,pre=100,L=70,amp=1.,treatment='shape',wide=True):
    return dict(box=asdict(box),lags=list(lags),fixed=list(fixed),f=list(f),columns=list(KEYS)+[f'prob_{i}' for i in range(box.nx)],order=['fixed','late_large','early_large'],centers=box.mesh()[0].tolist(),pre=pre,L=L,amp=amp,treatment=treatment,wide=wide)
def divide(y,nfix=len(FIXED)):
    assert (y.shape[-3]-nfix)%2==0
    return (y[...,:nfix,:,:],*np.split(y[...,nfix:,:,:],2,axis=-3))
def save_batch(out,worlds,fooddict,batch=8,**kw):
    from gpu import cp
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    spec=axes(**kw)
    spec.update(food={k:asdict(v) for k,v in fooddict.items()},worlds=len(worlds),batch=batch)
    dump(out/'worlds.csv',record(worlds))
    spec['world_sha']=sha(out/'worlds.csv')
    if (out/'axes.json').exists() and get(out/'axes.json')!=spec:raise ValueError('plan differs, choose a new output directory')
    put(out/'axes.json',spec)
    t=time.perf_counter()
    start=utc()
    for key,food in fooddict.items():
        for i in range(0,len(worlds),batch):
            chunk=worlds[i:i+batch]
            stem=out/f'{key}_{i:04d}.npz'
            rec=stem.with_suffix('.json')
            if stem.exists() and rec.exists() and sha(stem)==get(rec)['sha256']:continue
            now=time.perf_counter()
            data,supply=gpu_panel(chunk,food=food,**kw)
            secs=time.perf_counter()-now
            with stem.with_suffix('.tmp').open('wb') as h:
                np.savez_compressed(h,data=data,supply=supply)
            stem.with_suffix('.tmp').replace(stem)
            cycles=max(spec['pre'],max(spec['fixed']))+2*(2*spec['L']+max(spec['lags']))
            N=len(chunk)*len(spec['f'])
            stats=dict(world0=i,worlds=len(chunk),settings=N,food=key,sha256=sha(stem),cycles=N*cycles,cpu_gpu_seconds=secs,arch=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),finished=utc())
            put(rec,stats)
            put(out/'progress.json',dict(start=start,stage=key,complete=i+len(chunk),n=len(worlds),elapsed=time.perf_counter()-t))
            print(key,i,round(secs,3),round(time.perf_counter()-t,1),flush=True)
def read_batch(out,key):
    out=Path(out);meta=get(out/'axes.json');res=[]
    for i in range(0,meta['worlds'],meta['batch']):
        stem=out/f'{key}_{i:04d}.npz'
        if get(stem.with_suffix('.json'))['sha256']!=sha(stem):raise ValueError('mismatch '+str(stem))
        with np.load(stem) as f:res.append(f['data'])
    return np.concatenate(res,0)
if __name__=='__main__':
    save_batch(OUT/'pilot',envelope(5),designs(),batch=8)
