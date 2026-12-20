"""BJ. Matched full-trajectory timing, identity and distribution checks."""
from community import *
from scipy.stats import wasserstein_distance,ks_2samp
import platform,psutil
from concurrent.futures import ThreadPoolExecutor
BJ=ECO/'validation'
BASESEED=582772611
def panel(i,seq):
    k=[.075,.10,.17,.27][i%4]
    u=dict(days=[2.,4.8][(i//4)%2],resource=[.48,.94][(i//8)%2],excess=[0.,.72][(i//16)%2],
           account=1.,meal=k,fecund=.87+.17*(i%3==2),fmr=(.25,.5,.8)[i%3],neutral=float(i in (2,26)),
           contrast=2. if i in (7,15,22,23) else 1.,predictable=.93)
    return spec(seed=seq,controls=u,competitor='absent' if i%7==0 else 'evolving',
        stage='base' if i in (3,13,22) else 'all',mode='isolated' if i%4==1 else 'native',
        force=('historic','dry','mixed','historic','wooded')[i%5])
def initial_bench(backend,worlds,nthreads):
    gpu=backend=='GPU'
    t=perf_counter();r=Simulator(device=gpu,single=False)
    init=perf_counter()-t
    prep=perf_counter()
    r.allocate(worlds);r.sync()
    start=perf_counter()
    out=r.run(keep=True)
    sec=perf_counter()-start
    size=sum(v.nbytes for v in out.values())
    metrics=dict(tag='GPU64' if gpu else 'CPU64',worlds=len(worlds),threads=nthreads,init=init,prepare=start-prep,
       run_get=sec,end_to_end=init+start-prep+sec,results_bytes=size)
    return out,metrics
def pooled(worlds,workers):
    def one(sub):
        r=Simulator(device=False)
        r.allocate(sub)
        return r.run(keep=True)
    a=perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        v=list(pool.map(one,[worlds[j::workers] for j in range(workers)]))
    output={}
    idx=np.concatenate([np.arange(len(worlds))[j::workers] for j in range(workers)])
    perm=idx.argsort()
    for k in v[0]:
        if k=='time':output[k]=v[0][k];continue
        axis=1 if k in ('snapshot','qc') else 0
        output[k]=np.take(np.concatenate([d[k] for d in v],axis=axis),perm,axis=axis)
    return output,perf_counter()-a
def compare(a,b):
    v={}
    for k in a:
        y=a[k].astype(float);x=b[k].astype(float)
        v[k]=dict(absolute=float(abs(y-x).max()),scaled=float(np.max(abs(y-x)/np.maximum(abs(y),1.))),
                  changed=int(np.sum(y!=x)),elements=y.size)
    v['census']=dict(changed=int(np.sum(a['qc'][...,:4]!=b['qc'][...,:4])))
    return v
def benchmark():
    BJ.mkdir(exist_ok=True,parents=True)
    w=[panel(i%32,BASESEED+i) for i in range(48)]
    host=psutil.cpu_count(logical=False)
    team=min(int(os.environ.get('APEX_JOBS','10')),host)
    args=dict(n=len(w),workers=team,host=platform.processor(),physical=host,logical=psutil.cpu_count(),device=model(),
              cap=64,model_turnovers=264,decisions_per_predator=24,precision='float64')
    with Meter(.3) as log:
        log.active='serial'
        a,stats=initial_bench('CPU',w,1)
        print('cpu',stats,flush=True)
        log.active='threaded'
        b,elapsed=pooled(w,team)
        print('CPU MT',elapsed,flush=True)
        args['cpu_single']=stats;args['cpu_team_s']=elapsed;args['cpu_mt_identity']=compare(a,b)
        del b
        log.active='cold_gpu'
        c,gs=initial_bench('GPU',w,1)
        print('CUDA',gs,flush=True)
        args['cuda_full']=gs;args['gpu_identity']=compare(a,c)
        del c
        ratios=[];warm=[]
        log.active='warm_gpu'
        for i in range(5):
            h,g=initial_bench('GPU',w,1)
            warm.append(g['end_to_end'])
            if i==0:args['gpu_replay']=compare(a,h)
            del h
        args['warmed_gpu_s']=warm
        args['cold_ratio_serial']=stats['end_to_end']/gs['end_to_end']
        args['warm_ratio_serial']=stats['run_get']/np.median(warm)
        args['warm_ratio_team']=elapsed/np.median(warm)
        args['breeder_epochs']=a['qc'][...,:4].sum(axis=(0,1,2)).tolist()
        args['summary']=log.stats()
        args['sections']={f:log.stats(f) for f in ('serial','threaded','cold_gpu','warm_gpu')}
        if log.records:dump(BJ/'benchmark_device.csv',log.records)
    print('identity',args['gpu_identity'],'ratios',args['cold_ratio_serial'],args['warm_ratio_team'],flush=True)
    put(BJ/'benchmark.json',args)
    np.savez_compressed(BJ/'replay_cpu.npz',**a)
def sample(sim,start,n,seed):
    w=[panel(i%32,seed+i) for i in range(start,start+n)]
    sim.allocate(w)
    v=sim.run(keep=True)
    room=v['terminal'];y=v['snapshot'][-1].sum(1)
    col=[FIELDS['focal.'+k] for k in ('mass','L','A','J','G','learn','retain','kg_body','fitness','held','carrion','kill')]
    q=v['qc']
    return dict(pop=room.astype('u2'),snapshots=v['snapshot'][:,:,:,[FIELDS[k+'.n'] for k in GUILDS]].astype('u2'),
        extant_t=(q[...,:4].sum(2)>0).sum(0).astype('u2'),n0=y[:,0].astype('u2'),focal=y[:,col]/np.maximum(1,y[:,0:1]),
        quality=q[...,7:12].max(axis=(0,2)),actor_steps=q[...,:4].sum((0,2)).astype('u4'))
def precision():
    BJ.mkdir(exist_ok=True,parents=True)
    with Meter(.7) as log:
        for tag,single,seed in [('dp',False,BASESEED+5000),('sp',True,BASESEED+5000),('rep',False,BASESEED+500000)]:
            s=Simulator(single=single)
            t=perf_counter()
            for start in range(0,4096,256):
                f=BJ/f'{tag}_{start}.npz';j=f.with_suffix('.json')
                if f.exists() and j.exists():assert get(j)['sha']==sha(f);continue
                log.active=tag
                a=sample(s,start,256,seed)
                with f.with_suffix('.tmp').open('wb') as h:np.savez_compressed(h,**a)
                f.with_suffix('.tmp').replace(f)
                put(j,dict(tag=tag,start=start,seed=seed,sha=sha(f)))
                if log.records:dump(BJ/'precision_device.csv',log.records)
                if (start+256)%1024==0:print(tag,start+256,round(perf_counter()-t,2),flush=True)
            del s
    put(BJ/'prec_hardware.json',dict(stats=log.stats(),device=model()))
    score()
def score():
    def read_data(tag):
        col=['pop','snapshots','focal','quality','n0','extant_t','actor_steps']
        out={c:[] for c in col}
        for i in range(0,4096,256):
            with np.load(BJ/f'{tag}_{i}.npz') as z:
                for k in col:out[k].append(z[k])
        return {k:np.concatenate(out[k],axis=int(k=='snapshots')) for k in col}
    a=read_data('dp');rows=[];diag=[]
    for label in ['sp','rep']:
        b=read_data(label)
        for j,name in enumerate(GUILDS):
            x=a['pop'][:,:,j].sum(1).astype(float);y=b['pop'][:,:,j].sum(1).astype(float)
            v=(x==0).astype(int)-(y==0).astype(int)
            diag.append(dict(target=label,guild=name,n=len(x),reference=int(np.sum(x==0)),other=int(np.sum(y==0)),mismatch=np.sum(v!=0),
                delta=np.mean(v),paired_se=v.std(ddof=1)/np.sqrt(len(x)),count_identical=np.sum(x==y),
                all_censuses_match=np.sum((a['snapshots'][:,:,:,j]==b['snapshots'][:,:,:,j]).all((0,2))),
                body_equal=np.sum(np.all(a['focal']==b['focal'],1))))
            rows.append(compare_col(label,'N_'+name,x,y))
        for j,k in enumerate(['log_m','L','A','J','G','learn','retain','kg_body','fitness','held','carrion','kill']):
            rows.append(compare_col(label,k,a['focal'][a['n0']>0,j],b['focal'][b['n0']>0,j]))
    dump(BJ/'distributions.csv',rows);dump(BJ/'extinction.csv',diag)
    print(pd.DataFrame(diag).to_string(index=False),flush=True)
def compare_col(label,k,x,y):
    return dict(target=label,measure=k,n=len(x),n2=len(y),mean1=x.mean(),mean2=y.mean(),
           ks=ks_2samp(x,y,method='asymp').statistic,w1=wasserstein_distance(x,y),
           variation=x.std(),relative_w=wasserstein_distance(x,y)/max(x.std(),1.e-15))
if __name__=='__main__':
    import sys
    if '--precision' in sys.argv:precision()
    elif '--score' in sys.argv:score()
    else:benchmark()