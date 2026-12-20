"""Secondary convergence test. Extend f and refine the context grid tenfold.
Prune only the volume of saved outputs, leaving all f and parameter worlds intact.
"""
from prospective import *
import time,sys
R=OUT/'dense'
FINE=np.round(np.arange(.0025,.9999,.0025),8)
SAMPLE=(0,40,160,320,600)
BASE=(1200,1600)
FIELDS=['x','sd','kg','h','z','P']
NAMES=('ends','log','arithmetic')
def thin(data,box=COARSE):
    s,p,q=divide(data,len(BASE))
    prop=s[:,-1,:,len(KEYS):]
    depth=np.array([valley(box.mesh()[0],r) for r in prop.reshape(-1,prop.shape[-1])]).reshape(*prop.shape[:2],5)
    return dict(stationary=s[:,-1][...,[KEYS.index(k) for k in FIELDS]],
        change=p[...,[KEYS.index(k) for k in FIELDS]]-q[...,[KEYS.index(k) for k in FIELDS]],
        edge=data[...,10:13].max((1,3)),
        settling=np.abs(s[:,-1,:,1]-s[:,-2,:,1]),depth=depth[...,3],split=depth[...,4].astype(np.uint8))
def run(blocks=2):
    R.mkdir(exist_ok=True,parents=True)
    put(R/'design.json',dict(f=FINE.tolist(),sample=SAMPLE,base=BASE,fields=FIELDS,blocks=blocks,spectra=NAMES,box=asdict(COARSE)))
    start=time.perf_counter()
    batch=4
    for j in range(blocks):
        w=worlds(j)
        for key in NAMES:
            for i in range(0,32,batch):
                stem=R/f'{key}_{j}_{i:02d}.npz'
                rec=stem.with_suffix('.json')
                if stem.exists() and rec.exists() and sha(stem)==get(rec)['sha256']:continue
                t=time.perf_counter()
                z,_=gpu_panel(w[i:i+batch],f=FINE,food=designs()[key],fixed=BASE,lags=SAMPLE)
                y=thin(z)
                assert y['stationary'].shape==(batch,len(FINE),len(FIELDS))
                np.savez_compressed(stem,**y)
                cycles=3080*batch*len(FINE)
                put(rec,dict(sha256=sha(stem),settings=batch*len(FINE),cycles=cycles,seconds=time.perf_counter()-t,done=utc()))
                print(j,key,i,round(time.perf_counter()-t,2),round(time.perf_counter()-start,1),flush=True)
def load_dense(k,j):
    a=[]
    for i in range(0,32,4):
        stem=R/f'{k}_{j}_{i:02d}.npz'
        assert sha(stem)==get(stem.with_suffix('.json'))['sha256']
        with np.load(stem) as f:a.append(dict(f))
    return {k:np.concatenate([x[k] for x in a]) for k in a[0]}
def scores(d,f=FINE):
    x=d['stationary'][...,0]
    h=abs(d['change'][:,2,:,0]);im=abs(d['change'][:,0,:,0])
    grad=abs(np.gradient(x,logit(f),axis=1))
    j=h.argmax(1)
    pred=grad.argmax(1)
    r=np.arange(len(x))
    target=h.max(1)
    eq=h.sum(1)/target
    rhalf=(h>=.5*target[:,None]).sum(1)
    return dict(peak=target,median=np.median(h,axis=1),average=h.mean(1),retained=target/im.max(1),
        support_width50=rhalf/(len(f)-1)*(f[-1]-f[0]),effective_width=eq/len(f)*(f[-1]-f[0]),
        f_star=f[j],f_grad=f[pred],max_grad=grad.max(1),sensitivity=h[r,pred]/target,
        immediate=h[r,im.argmax(1)]/target,miss=abs(f[j]-f[pred]),edge=d['edge'][r,j],split=d['split'].max(1),depth=d['depth'].max(1),
        pileup=(d['edge'][r,j]>.15),drift=d['settling'][r,j],peak_geometric=np.expm1(target))
def process():
    frames=[];pairs=[]
    for j in range(get(R/'design.json')['blocks']):
        records={}
        for k in NAMES:
            z=load_dense(k,j)
            h=abs(z['change'][:,2,:,0])
            records[k]=h
            for label,f in [('coarse',FGRID),('refined',FINE[(FINE>=.1)&(FINE<=.95)]),('extended',FINE)]:
                ix=np.searchsorted(FINE,f)
                np.testing.assert_allclose(FINE[ix],f,atol=1e-12)
                sl={u:(y[:,:,ix] if u=='change' else y[:,ix]) for u,y in z.items()}
                summary=scores(sl,f)
                frame=pd.DataFrame(summary)
                frame.insert(0,'block',j);frame.insert(1,'world',range(32))
                frame.insert(2,'spectrum',k);frame.insert(3,'domain',label)
                frames.append(frame)
                if label=='coarse':
                    ref=read_batch(OUT/'landscape'/f'block_{j:02d}',k)
                    np.testing.assert_allclose(sl['change'][:,2,:,0],signed_effect(divide(ref)),atol=1e-10)
        for key in NAMES[1:]:
            a=records['ends'];b=records[key]
            for label,ix in [('extended',np.ones(len(FINE),bool)),('refined',(FINE>=.1)&(FINE<=.95))]:
                x,y=a[:,ix],b[:,ix]
                pairs.extend(dict(block=j,world=i,domain=label,replacement=key,ratio=x[i].max()/y[i].max(),average_win=x[i].mean()>y[i].mean(),median_win=np.median(x[i])>np.median(y[i]),end_larger=np.mean(x[i]>y[i]),max_local_reversal=np.max(y[i]-x[i])) for i in range(len(x)))
    s=pd.concat(frames,ignore_index=True)
    s.to_csv(R/'check.csv',index=False)
    dump(R/'pairs.csv',pairs)
    print(s.groupby(['spectrum','domain'])[['peak','average','sensitivity','immediate','miss','support_width50','effective_width','split']].mean().round(4).to_string())
    print(pd.DataFrame(pairs).groupby(['replacement','domain'])[['ratio','average_win','median_win','end_larger']].mean())
if __name__=='__main__':
    if 'score' not in sys.argv:run()
    process()
