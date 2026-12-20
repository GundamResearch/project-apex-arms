"""P. Replay only the temporal texture of a marine record. Equal budgets by construction.
The two signs are assumptions. No mapping to terrestrial temperatures, survival,
calendar years, a present food web or a literal extrapolation of a fossil species.
"""
from io_apex import *
from dataclasses import asdict
from context_holdout import METRICS,measure as projected,targets,SPECTRA
from design import record,envelope
from population import *
import numpy as np,pandas as pd,sys,time
from scipy.optimize import brentq
from scipy.special import expit,logit
R=OUT/'texture'
SEEDS_P=[73342363+6329*j for j in range(8)]
FS=(.25,.50,.65,.735,.80,.875,.95)
STEPS=(1,6,36,216)
FIX=12
PRE=100
AFTER=(0,40,160,600)
TILES=132
INTSEED=33963750
def measure(a):
    ok=a[:,:np.prod(COARSE.shape())].sum(1)>1e-160
    if np.all(ok):return projected(a)
    x=np.full((len(a),len(METRICS)),np.nan)
    if ok.any():x[ok]=projected(a[ok])
    x[~ok,METRICS.index('density')]=a[~ok,:np.prod(COARSE.shape())].sum(1)
    return x
@lru_cache(maxsize=2)
def pattern():
    g=pd.read_csv(OUT/'observations'/'isotope_template.csv')
    assert len(g)==TILES and np.allclose(np.diff(g.Ma_mid),-.5)
    a=g.centered.values
    o=np.arange(TILES)
    perm=np.random.default_rng(INTSEED)
    section=np.r_[o[:FIX],perm.permutation(o[FIX:-FIX]),o[-FIX:]]
    scramble=perm.permutation(o)
    return a,section,scramble
def share(a,f):
    t=brentq(lambda c:expit(a+c).mean()-f,-12.,12.)
    z=expit(a+t)
    np.testing.assert_allclose(z.mean(),f,atol=1.e-12,rtol=1.e-12)
    return z
@lru_cache(maxsize=32)
def profiles(f,kind):
    food=SPECTRA[kind]
    a,section,scramble=pattern()
    base=targets(np.array([f]),food)
    series=dict(fixed=np.tile(base,(TILES,1)))
    for key,sign in [('plus',1.),('minus',-1.)]:
        p=share(2.*sign*a,f)
        q=targets(p,food)
        series.update({key+'_order':q,key+'_reverse':q[::-1],key+'_permute':q[scramble],
            key+'_inside':q[section],key+'_average':np.tile(q.mean(0),(TILES,1))})
        for arr in list(series.values())[-5:]:np.testing.assert_allclose(q.sum(0),arr.sum(0),atol=2.e-11,rtol=1.e-13)
        np.testing.assert_array_equal(series[key+'_inside'][-FIX:],q[-FIX:])
        np.testing.assert_array_equal(series[key+'_inside'][:FIX],q[:FIX])
        np.testing.assert_allclose(q.sum(1),1.,atol=2.e-12)
        np.testing.assert_allclose(q@np.linspace(0.,1.,food.bins),p,atol=1.e-11)
    weight=np.exp(.40*a);p=(weight/weight.mean())[:,None]*base
    series['scale_order']=p;series['scale_reverse']=p[::-1]
    np.testing.assert_allclose(p.mean(0),base[0],atol=1.e-12)
    return series
def prepare():
    R.mkdir(parents=True,exist_ok=True)
    data=[]
    for kind in SPECTRA:
        for f in FS:
            for name,q in profiles(f,kind).items():
                p=q@np.linspace(0.,1.,q.shape[1])/q.sum(1)
                data.extend(dict(spectrum=kind,f=f,history=name,bin=i,mean_position=v,total=q[i].sum()) for i,v in enumerate(p))
    d=pd.DataFrame(data)
    d.to_csv(R/'paths.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    settings=dict(seed=INTSEED,seeds=SEEDS_P,contexts=FS,names=list(profiles(FS[0],'ends')),spectra=list(SPECTRA),bins=TILES,timing=STEPS,
        columns=METRICS,pre=PRE,after=AFTER)
    put(R/'plan.json',settings)
    return settings
def design(block):
    return envelope(4,SEEDS_P[block]) if block>=0 else [BASELINE]
def path(kind,j):
    return R/('anchor_'+kind if j<0 else f'{kind}_{j:02d}')
def tensor(kind,grid):
    return np.stack([np.stack(list(profiles(f,kind).values())) for f in grid])
def simulate_batch(kind,worlds,grid=FS,durations=STEPS):
    from gpu import Batch,pack,cp
    food=SPECTRA[kind];ms=[Population(w,COARSE,food) for w in worlds]
    batch=Batch(ms,True)
    seq=tensor(kind,grid);nf,ns,B,G=seq.shape
    num=len(ms);batchsize=num*nf*ns
    owner=np.repeat(np.arange(num,dtype=np.int32),nf*ns)
    sets=np.array([w.stock for w in worlds])[:,None,None,None,None]*seq
    sets=sets.reshape(batchsize,B,G)
    base=np.tile(seq[:,0,0,None,:],(num,1,ns,1))*np.array([w.stock for w in worlds])[:,None,None,None]
    base=base.reshape(-1,G)
    init=pack([m.initial() for m in ms])[owner]
    data=[]
    # Independent of history. Duplicate starts to keep occupancy on the device.
    batch.init(init,np.repeat(base[:,None,:],PRE,1),owner)
    batch.execute(32)
    common=batch.output()
    stats0=measure(common)
    # Small host->device transfers for textures. Cache constant stretches on the GPU.
    for length in durations:
        vals=[stats0];first=common
        batch.init(first,sets,owner)
        z=batch.sequence
        for i in range(B):
            if length==1:batch.step(i,1)
            else:
                batch.sequence=cp.ascontiguousarray(cp.broadcast_to(z[:,i:i+1],(batchsize,length,G)))
                batch.execute(32)
            vals.append(measure(batch.output()))
        batch.sequence=cp.repeat(cp.asarray(base[:,None,:]),AFTER[-1],1)
        for left,right in zip(AFTER,AFTER[1:]):
            batch.execute(32,left,right)
            vals.append(measure(batch.output()))
        # [model,context,history,snapshot,feature]
        data.append(np.stack(vals,1).reshape(num,nf,ns,len(vals),-1))
    data=np.stack(data,1)
    assert np.isfinite(data[...,METRICS.index("density")]).all()
    return data
def simulate():
    t=time.perf_counter();settings=prepare()
    count=0
    for j in [-1,*range(len(SEEDS_P))]:
        worlds=design(j)
        for kind in SPECTRA:
            f=path(kind,j).with_suffix('.npz');meta=f.with_suffix('.json')
            total=len(worlds)*len(FS)*len(settings['names'])*(PRE+sum(x*TILES+AFTER[-1] for x in STEPS))
            count+=total
            if meta.exists() and f.exists() and get(meta)['sha']==sha(f):continue
            begin=time.perf_counter()
            block=simulate_batch(kind,worlds)
            with f.with_suffix('.tmp').open('wb') as handle:np.savez_compressed(handle,v=block)
            f.with_suffix('.tmp').replace(f)
            put(meta,dict(block=j,settings=[asdict(w) for w in worlds],sha=sha(f),steps=total,seconds=time.perf_counter()-begin,done=utc()))
            print(j,kind,block.shape,round(time.perf_counter()-begin,2),round(time.perf_counter()-t,2),flush=True)
    put(R/'clock.json',dict(steps=count,wall=time.perf_counter()-t,done=utc()))
def load(kind,j):
    file=path(kind,j).with_suffix('.npz')
    assert sha(file)==get(file.with_suffix('.json'))['sha']
    return np.load(file)['v']
def sample_cpu(w,kind,f,name,length):
    from native import Native,has_simd
    m=Population(w,COARSE,SPECTRA[kind])
    schedule=profiles(f,kind)
    base=schedule['fixed'][0][None,:]
    times=np.r_[PRE+np.arange(TILES+1)*length,PRE+length*TILES+np.array(AFTER[1:])]
    u=w.stock*np.r_[np.repeat(base,PRE,0),np.repeat(schedule[name],length,0),np.repeat(base,AFTER[-1],0)]
    sim=Native(m,has_simd());v,s=sim.trace(u,times=times)
    return measure(np.stack([np.r_[p.P,p.R.ravel()] for p in s.values()]))
def check():
    rows=[]
    for kind in SPECTRA:
        for j in [-1,*range(len(SEEDS_P))]:
            vs=load(kind,j);names=list(profiles(FS[0],kind));ws=design(j)
            for t in range(2):
                i=(5*j+9*t)%len(ws);l=(t+2*j)%len(STEPS);a=(4*j+t)%len(FS);h=(9*j+5*t)%len(names)
                y=sample_cpu(ws[i],kind,FS[a],names[h],STEPS[l])
                x=vs[i,l,a,h]
                np.testing.assert_array_equal(np.isnan(x),np.isnan(y))
                err=np.nanmax(abs(x-y)/(1.+abs(y)))
                assert err<2.e-7,(i,l,a,h,err)
                rows.append(dict(spectrum=kind,block=j,world=i,length=STEPS[l],f=FS[a],path=names[h],error=err,max_x=abs(x[:,0]-y[:,0]).max(),max_kg=abs(x[:,2]-y[:,2]).max()))
    dump(R/'crosscheck.csv',rows)
    print('Maximum',max(r['error'] for r in rows))
def smoke():
    for kind in SPECTRA:
        vs=simulate_batch(kind,[BASELINE],[.7],[1,4])
        for j,l in enumerate([1,4]):
            a=sample_cpu(BASELINE,kind,.7,'plus_inside',l)
            z=vs[0,j,0,4]
            assert list(profiles(.7,kind))[4]=='plus_inside'
            print(kind,l,float(np.max(abs((z-a)/(1.+abs(a))))))
            np.testing.assert_allclose(a,z,atol=1.e-9,rtol=1.e-10)
if __name__=='__main__':
    for a in sys.argv[1:]:{'smoke':smoke,'simulate':simulate,'check':check}[a]()
