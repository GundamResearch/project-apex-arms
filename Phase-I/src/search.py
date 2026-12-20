"""Two matched size regimes x three independent replicates x two proposal rules.
Evolutionary decomposition and exact dominance on a bounded archive. Checkpoints are atomic per generation.
"""
from engine import *
from monitor import Meter
import time,math,sys,argparse
from scipy.stats import qmc
import moocore
from pathlib import Path
POP=65536;GEN=16
SEEDS=(182311,594719,812533)
BASE={k:float(v) for k,v in evaluate(X0).items()}
NO=['bite','motion','yaw','reserve','economy','reach']
fx=OUT.index('feasible')
STAGE=RES/'search'
def obj(y,xp=np):
    r=lambda k:y[OUT.index(k)]/BASE[k]
    values=xp.stack((r('bite'),xp.sqrt(r('accel')*r('brake')),r('alpha'),r('margin'),1./r('cost'),r('reach')))
    # Monotone squashing with a finite reference. Invalid values are discarded by the caller.
    return (values-1.)/(values+1.)*2
def ratios(y):
    # All nine scores use the convention higher is better, Stan = 1.
    v=np.array([y[OUT.index(k)]/BASE[k] for k in ['bite','accel','brake','alpha','lat','margin','cost','reach','foot_kpa']])
    v[[6,8]]=1./v[[6,8]]
    return v
def non_dom(z):
    return np.asarray(moocore.is_nondominated(z.T,maximise=True,keep_weakly=False))
def uniform(n,seed,fix):
    assert n & (n-1)==0
    seq=qmc.Sobol(N+1,scramble=True,seed=seed).random_base2(int(math.log2(n))).T
    y=LOW[:,None]+seq[:N]*(HIGH-LOW)[:,None]
    # 1/2 global, 1/2 near-reference, without concentrating density on the boundaries
    amount=np.where(seq[-1]<.50,1.,.32)
    y=X0[:,None]+amount*(y-X0[:,None])
    y[25]=np.rint(y[25])
    if fix:y[0]=1.
    return np.ascontiguousarray(y,dtype='f4')
def mutation(pop,parents,ids,rng,gen):
    n=pop.shape[1];offspring=7*n//8
    ix=rng.integers(0,parents.shape[1],size=(2,offspring))
    x=parents[:,ix[0]];y=parents[:,ix[1]]
    mix=rng.uniform(-.15,1.15,(N,offspring))
    # Short steps exploit parent neighbourhoods, longer steps test correlated changes.
    width=.15*(.80**(gen-1))+.022
    p=(x+mix*(y-x))+rng.normal(size=(N,offspring))*width*(HIGH-LOW)[:,None]*(.08+.92*(rng.random((N,offspring))<.29))
    scale=(HIGH-LOW)[:,None];std=(p-LOW[:,None])/scale
    p=LOW[:,None]+(1.-abs((std%2.)-1.))*scale # reflect at a physical bound
    p[25]=np.rint(p[25])
    if np.all(pop[0]==1.):p[0]=1.
    pop[:,:offspring]=p
    gene=np.full((2,n),-1,np.int32);gene[:,:offspring]=ids[ix]
    return gene
def weights(seed,size):
    rng=np.random.default_rng(seed)
    w=np.vstack([rng.dirichlet(np.ones(6)*.85,size//2),rng.dirichlet(np.ones(6)*4,size-size//2)])
    w=np.maximum(w,.008);w/=w.sum(1)[:,None];w[:2]=1./6
    w[3:21:3]=np.eye(6)*.994+.001
    return np.ascontiguousarray(w,dtype='f4')
@lru_cache(None)
def leader_kernel():
    import cupy as cp
    return cp.RawKernel((ROOT/'src/directions.cu').read_text('utf8'),'lead')
def leaders(z,w):
    import cupy as cp
    assert w.shape[1]==6 and z.shape[0]==6 and z.dtype==cp.float32
    idx=cp.empty(len(w),dtype=cp.int32)
    leader_kernel()((len(w),),(256,),(cp.ascontiguousarray(z),cp.asarray(w),idx,np.int32(z.shape[1]),np.int32(6)))
    return np.unique(cp.asnumpy(idx))
def rank_indices(A,Y,seed,champ,dirs=1536):
    import cupy as cp
    # ranking stays on GPU. All proposed cases and outcomes are also retained on disk.
    valid=cp.flatnonzero(Y[fx]>=1.)
    z=obj(Y[:,valid],cp)
    keep=leaders(z.astype(cp.float32),weights(seed,dirs))
    sub=cp.asnumpy(valid[keep])
    # Keep additional feasible points with a robust floor to avoid a pure specialist archive.
    m=cp.stack([Y[OUT.index(k),valid]/BASE[k] for k in ['bite','accel','brake','alpha','lat','margin','reach']]+[BASE[k]/Y[OUT.index(k),valid] for k in ['cost','foot_kpa']])
    h=cp.min(m,axis=0)+.05*cp.mean(cp.log(cp.maximum(m,.001)),axis=0)
    top=cp.asnumpy(valid[cp.argpartition(-h,min(127,len(h)-1))[:128]])
    sub=np.unique(np.r_[sub,top]).astype(np.int32)
    # Independent uniform feasible subsample is not used as parents.
    control=cp.asnumpy(valid[np.random.default_rng(seed+19).choice(len(valid),min(len(valid),320),replace=False)]).astype(np.int32)
    wins=cp.all(m>=1.,axis=0)&cp.any(m>=1.05,axis=0)
    return sub,control,int(valid.size),int(wins.sum()),float(h.max())
def front_archive(A,Y,ids,seed,nmax=2400):
    import cupy as cp
    z=obj(Y)
    nd=np.flatnonzero(non_dom(z))
    if len(nd)>nmax:
        sz=z[:,nd]
        select=leaders(cp.asarray(sz,dtype=cp.float32),weights(seed,2048))
        left=np.setdiff1d(np.arange(len(nd)),select)
        fill=np.random.default_rng(seed+101).choice(left,nmax-len(select),replace=False)
        nd=nd[np.r_[select,fill]]
    return np.ascontiguousarray(A[:,nd]),np.ascontiguousarray(Y[:,nd]),np.ascontiguousarray(ids[nd])
def save_npz(p,**fields):
    t=p.with_suffix('.partial')
    with t.open('wb') as f:np.savez(f,**fields)
    t.replace(p)
def run(name,fix,guide,seed,mon,steps=GEN,batch=POP,home=STAGE):
    import cupy as cp
    path=home/name;path.mkdir(parents=True,exist_ok=True)
    mon.stage=name
    store=path/'run.json'
    meta=readj(store) if store.exists() else dict(code=name,seed=seed,fixed=fix,guided=guide,generations=steps,batch=batch,rows=[],outputs=OUT,variables=NAMES)
    assert meta['batch']==batch and meta['generations']==steps
    for gen in range(steps):
        stamp=time.perf_counter()
        p=path/f'g{gen:02d}.npz'
        if len(meta['rows'])>gen:
            assert p.exists()
            ar=np.load(p)
            elite=tuple(ar[key] for key in ('EA','EY','EI'))
            continue
        # The first generation shares a distribution, not cases, with the random control.
        seed0=seed+gen*37003+(0 if guide else 17457043)
        x=uniform(batch,seed0,fix)
        rng=np.random.default_rng(seed0+17)
        gene=np.full((2,batch),-1,dtype=np.int32)
        if gen>0 and guide:gene=mutation(x,elite[0],elite[2],rng,gen)
        prep=time.perf_counter()-stamp
        a=cp.asarray(x);y=device(a)
        if not bool(cp.isfinite(y).all()):raise RuntimeError('invalid kernel values')
        selected,checks,nvalid,nwins,best=rank_indices(a,y,seed0+311,None)
        Y=cp.asnumpy(y)
        ids=gen*batch+selected
        inc=(x[:,selected],Y[:,selected],ids)
        if gen:inc=tuple(np.concatenate([i,j],axis=i.ndim-1) for i,j in zip(inc,elite))
        elite=front_archive(*inc,seed0+741)
        save_npz(p,A=x,Y=Y,parents=gene,leaders=selected,random_check=checks,EA=elite[0],EY=elite[1],EI=elite[2])
        rec=dict(gen=gen,seed=seed0,feasible=nvalid,strict_screen=nwins,elite=len(elite[2]),floor_plus_log=best,
            prep_s=prep,wall_s=time.perf_counter()-stamp,sha256=sha(p))
        meta['rows'].append(rec);writej(store,meta)
        if gen in (0,7,15) or steps<GEN:print(name,gen,nvalid,nwins,len(elite[2]),round(best,4),round(rec['wall_s'],3),flush=True)
    er=ratios(elite[1])
    return dict(code=name,fixed=fix,guided=guide,seed=seed,n=steps*batch,feasible=sum(d['feasible'] for d in meta['rows']),
        strict_count=sum(d['strict_screen'] for d in meta['rows']),elite_n=len(elite[2]),best_floor=float(er.min(0).max()),
        **{'max_'+key:float(er[i].max()) for i,key in enumerate(['bite','accel','brake','alpha','lat','margin','economy','reach','foot'])},elapsed_s=sum(d['wall_s'] for d in meta['rows']))
def runs():
    for j,seed in enumerate(SEEDS):
        for fixed in [True,False]:
            for guide in [False,True]:
                label=('F' if fixed else 'O')+('E' if guide else 'R')+str(j+1)
                yield label,fixed,guide,seed+int(not fixed)*100001
def main():
    import cupy as cp
    build()
    if '--test' in sys.argv:
        with Meter('pilot') as m:print(run('pilot_'+str(time.time_ns()),True,True,220167,m,steps=3,batch=16384,home=W))
        return
    start=time.perf_counter()
    with Meter('search',.1) as m:
        rows=[]
        for args in runs():
            result=run(*args,m)
            rows.append(result)
            table(RES/'screen_runs.csv',rows)
            checkpoint('screen_run',**result)
    print('elapsed',time.perf_counter()-start,'total',sum(x['n'] for x in rows))
if __name__=='__main__':main()