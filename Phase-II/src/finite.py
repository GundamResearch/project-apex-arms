"""Demographic ensemble for protocol/06_finite.md. Replicates cluster by fork."""
from counts import *
from ensembles import schedules
from design import designs
from concurrent.futures import ThreadPoolExecutor
import time,sys
import pandas as pd
from dataclasses import asdict
R=OUT/'census'
FS=(.60,.70,.735,.76,.775,.79,.84,.90)
SCALES=(25,100,500,2500,12500)
STYLES=('ends','partial','log')
H=(0,12,40,80,120,160,240,320,480,600)
COUNT=128
STUDY=19837713
ARM=('early_a','late_a','early_b','late_b')
def getpaths(m,f,L=70,h=600,pre=100):
    target=schedules(m,[f])[:,0,:]
    fixed=np.tile(target[0],(pre,1))
    early,late=[np.repeat(target[k],[L,L,h],0) for k in [[2,1,0],[1,2,0]]]
    return fixed,early,late
def rep(model,seq,scale,keys):
    def seed(k):return make_seed(STUDY,*keys,k)
    base=integer_start(model.m,scale,seed(0))
    prefix,plus,minus=seq
    x,pre,loss=model.sample(base,prefix,[len(prefix)],scale,seed(1))
    y=np.empty((4,len(H),len(COUNT_KEYS)))
    extinct=np.empty(4,np.int32)
    executed=len(prefix) if loss<0 else loss
    for i,a in enumerate([plus,minus,plus,minus]):
        z,y[i],end=model.sample(x,a,np.array(H)+140,scale,seed(2+i))
        extinct[i]=end
        executed+=len(a) if end<0 else end
    return pre[0],loss,y,extinct,executed
def jobspec(styles=STYLES):
    for g,key in enumerate(styles):
        for i,f in enumerate(FS):
            for j,k in enumerate(SCALES):yield g,i,j,key,f,k
def run():
    R.mkdir(exist_ok=True,parents=True)
    settings=dict(styles=STYLES,scale=SCALES,opportunity=FS,repeats=COUNT,h=H,columns=COUNT_KEYS,
        arm_order=ARM,seed=STUDY,box=asdict(COARSE),world=asdict(BASELINE),pre=100,L=70,amplitude=1.)
    put(R/'axes.json',settings)
    dump(R/'rng_check.csv',validate_random())
    jobs=int(os.environ.get('APEX_JOBS',16))
    start=time.perf_counter()
    with ThreadPoolExecutor(jobs) as pool:
        engines=[Census(Population(BASELINE,COARSE,designs()[key])) for key in STYLES]
        for g,i,j,key,f,k in jobspec():
            stem=R/f'run_{g}_{i}_{j}.npz';manifest=stem.with_suffix('.json')
            if stem.exists() and manifest.exists() and sha(stem)==get(manifest)['sha256']:continue
            model=engines[g]
            conditions=getpaths(model.m,f)
            def work(t):
                return rep(model,conditions,k,(g,i,j,t))
            t=time.perf_counter()
            runs=list(pool.map(work,range(COUNT)))
            z=list(zip(*runs))
            np.savez_compressed(stem,first=np.stack(z[0]),before=np.array(z[1]),values=np.stack(z[2]),extinct=np.stack(z[3]),updates=np.array(z[4]))
            info=dict(spectrum=key,f=f,scale=k,repeats=COUNT,complete=utc(),jobs=jobs,executed=int(np.sum(z[4])),scheduled=COUNT*(100+4*(140+max(H))),elapsed=time.perf_counter()-t,sha256=sha(stem))
            put(manifest,info)
            print(g,i,j,round(info['elapsed'],1),round(time.perf_counter()-start,1),flush=True)
def read(g,i,j,folder=R):
    path=folder/f'run_{g}_{i}_{j}.npz'
    assert sha(path)==get(path.with_suffix('.json'))['sha256']
    with np.load(path) as h:return dict(h)
def stats(x):
    v=x[np.isfinite(x)]
    return (np.mean(v),np.std(v,ddof=1)/np.sqrt(len(v))) if len(v)>1 else (np.nan,np.nan)
def conditional(y,ix=1):
    # complete duplicates supply an unbiased comparison to same-order mean square contrasts
    ok=np.isfinite(y[:,:,ix])
    q=y[:,:,ix]
    d=q[:,1::2]-q[:,0::2]
    null=q[:,2:]-q[:,:2]
    full=ok.all(1)
    x=d[full]
    a,b=stats(x.mean(1))
    def avg(z):return z.mean() if z.size else np.nan
    mag=abs(x).mean(1)
    noise=abs(null[full]).mean(1)
    n1,s1=stats(d[:,0]);n2,s2=stats(d[:,1])
    # signed contrast and noise-adjusted E[(true difference)^2 | all four survive].
    # Replicate products cancel independent zero-mean outcome noise.
    cross,s_cross=stats(x[:,0]*x[:,1])
    return dict(mean=a,se=b,n4=int(full.sum()),primary=n1,primary_se=s1,n2=int(np.isfinite(d[:,0]).sum()),
        primary_B=n2,se_B=s2,absolute=avg(mag),noise=avg(noise),positive=avg(x>0),energy=cross,energy_se=s_cross,
        rms=np.sqrt(avg(x*x)),null_rms=np.sqrt(avg(null[full]**2)),standardized=a/(np.sqrt(avg(null[full]**2))+1.e-14))
def continuous(style,f):
    m=Population(BASELINE,COARSE,designs()[style])
    a,b,c=getpaths(m,f)
    eng=Native(m,has_simd())
    init=eng.run(a)
    def read(q):
        r=m.stats(q)
        return np.array([r[k] for k in ['x','number','small_share','sd_x','kg','h','z']])
    return np.array([[read(s) for s in eng.trace(seq,init,np.array(H)+140)[1].values()] for seq in (b,c)])
def run_summary():
    rows=[];state=[]
    for g,i,j,key,f,k in jobspec():
        if j==0:exp=continuous(key,f)
        z=read(g,i,j);v=z['values'];pre=z['before'];ext=z['extinct']
        assert np.all((ext[pre>=0]==0))
        for b,h in enumerate(H):
            y=v[:,:,b,:]
            valid=y[:,:,0]>0
            assert np.array_equal(valid,(ext<0)|(ext>h+140))
            survival=valid.astype(float)
            delta,se=stats(survival[:,1::2].mean(1)-survival[:,0::2].mean(1))
            label=dict(spectrum=key,f=f,scale=k,lag=h,n=len(y),prefix_survive=int((pre<0).sum()),
                early_alive=int(valid[:,0::2].sum()),late_alive=int(valid[:,1::2].sum()),survival_delta=delta,survival_se=se,reference=exp[1,b,0]-exp[0,b,0])
            row=conditional(y);q=conditional(y,6)
            rows.append(dict(**label,**row,kg_diff=q['mean'],kg_se=q['se'],ref_kg=exp[1,b,4]-exp[0,b,4]))
            for a,when in enumerate(('early','late')):
                fpath=y[:,a::2].reshape(-1,y.shape[-1])
                density=fpath[:,0]
                work=fpath[density>0]
                mu=stats(work[:,1])[0]
                amount=work[:,5]
                pred=exp[a,b]
                def avg(t):return np.mean(t) if len(t) else np.nan
                state.append(dict(**label,arm=when,ref_x=pred[0],x=mu,N_alive=avg(work[:,0]*k),N=avg(density*k),ref_N=pred[1]*k,
                    sd=avg(np.sqrt(np.maximum(0.,work[:,2]-work[:,1]**2))),ref_sd=pred[3],small=avg(amount),ref_small=pred[2],
                    small_absent=avg(amount<1.e-10),large_absent=avg(amount>1.-1.e-10),ref_small_animals=pred[2]*pred[1]*k,head=avg(work[:,3]),leg=avg(work[:,4]),edge=avg(work[:,9])))
    f=pd.DataFrame(rows)
    f.to_csv(R/'estimates.csv',index=False)
    pd.DataFrame(state).to_csv(R/'states.csv',index=False)
    print(f[(f.lag==160)&(f.f==.76)][['spectrum','scale','reference','n4','mean','se','absolute','noise','positive','energy']].round(4).to_string(index=False))
if __name__=='__main__':
    if 'summary' not in sys.argv:run()
    run_summary()
