"""CM2. Checkpointed host/device histories. CPU workers import this module under spawn."""
from live_approach import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import psutil
from native import has_simd
TRIO=['active','paid_F','silent_F']
TACTICS=['forward','sides','flexible']
def source_cm():
    known=design_ch('main')
    files=['live_approach.py','live_approach.h','live_policy.h','live_tally.h','pursuit.h','live_sweep.py']
    return dict(source=known['code']|{f:sha(ROOT/'src'/f) for f in files},inputs=known['inputs'],
        generated=hashlib.sha256(compiled_cm().encode()).hexdigest(),summary=SUMMARY_CM,steps=264,turns=24,
        regions=list(KEYS),windows=SLICES,genes=GENE_NAMES,prey=ACCOUNT,channels=TXNAMES,claims=LOG_FIELDS,
        transfers=MARKET,seed=SEED,cap=64)
def design_cm():
    cells=[]
    for delay,task in product([.5,.75],range(3)):
        h=condition_cm(TACTICS[task],277,library=task,lag=delay)
        for mode in TRIO:cells.append(dict(h=h,policy=mode,link='attached'))
    return dict(group='thin',n=2048,width=16,cells=cells,**source_cm())
def trace_path(plan,j,off):
    return CM/plan['group']/f'c{j:03d}_{off:04d}.npz'
def summarize_cm(s,z,m,h,p,a):
    v=s.host(s.expenditure)
    assert np.isfinite(v).all() and v.min()>=0 and not v[...,15].any()
    np.testing.assert_array_equal(v[...,10]+v[...,12],v[...,1])
    np.testing.assert_array_equal(v[...,11]+v[...,13],v[...,9])
    assert (v[...,1]<=s.turns*v[...,0]).all() and (v[...,1]>=v[...,2]).all()
    assert (v[...,2]>=v[...,3]).all() and (v[...,3]>=v[...,4]).all()
    assert (v[...,9]<=v[...,8]).all()
    if h['physical']['mouth']==0.:assert not v[...,8].any()
    elif h['physical']['mouth']==1.:np.testing.assert_array_equal(v[...,8],v[...,1])
    w=v.sum(0)
    np.testing.assert_array_equal(w[...,0],z['market'][...,6])
    np.testing.assert_allclose(w[...,5],z['claims'][...,0]-z['claims'][...,13],rtol=1.e-11,atol=1.e-5)
    m.update(kinematics=v.sum((0,1)).tolist(),paths=int(v[...,2].sum()),uncertain=int(v[...,14].sum()),contacts=int(v[...,3].sum()))
    keep={k:z[k] for k in ['start','end','contributions','terminal','claims','market','opening','evo','prey_term']}
    keep['out_persistence']=z['terminal'][:,:,0].sum(1)>0
    keep['energy']=np.stack([v[i:j].sum(0) for i,j in SLICES.values()],axis=1)
    keep['history']=np.concatenate([v.reshape(264,len(w),-1),s.host(s.transfer).sum(2).reshape(264,len(w),-1)],-1).sum(1)
    keep['series_ch']=z['series_ch']
    return keep
def validate_cm(h,x,m,n,off):
    validate_ch(h,x,m,n,off)
    Q=x['energy'][:,3]
    np.testing.assert_allclose(Q.sum(0),m['kinematics'],rtol=1.e-11,atol=1.e-6)
    np.testing.assert_array_equal(Q[...,0],x['market'][...,6])
    assert int(Q[...,2].sum())==m['paths'] and not Q[...,15].any()
    assert all(np.isfinite(y).all() for y in x.values())
def invoke_cm(s,h,policy,link,n,off):
    z,m=invoke_ch(s,h,policy,link,n,off)
    keep=summarize_cm(s,z,m,h,policy,link)
    validate_cm(h,keep,m,n,off)
    return keep,m
@lru_cache(maxsize=2)
def engine(device):return Direct(device=device)
def initialize():
    if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    assert has_simd()
    engine(False)
def worker(job):
    group,sig,j,slot,n,off,device=job
    h=slot['h']
    target=trace_path(dict(group=group),j,off)
    t0=perf_counter()
    if target.exists() and target.with_suffix('.json').exists():
        m=get(target.with_suffix('.json'))
        assert m['design']==sig and m['sha']==sha(target) and m['cell']==j and m['key']==off
        return dict(resume=True,elapsed=0.,n=n,cell=j,key=off)
    s=engine(device)
    z,m=invoke_cm(s,h,slot['policy'],slot['link'],n,off)
    dt=perf_counter()-t0
    arch='CUDA sm120' if device else 'C17 x86-64-v4'
    memory=psutil.Process().memory_info().rss/2**20
    meta=dict(design=sig,cell=j,precision='binary64',implementation=arch,pid=os.getpid(),process_mb=memory,elapsed=dt)
    checkpointer(target,m|meta,z)
    return dict(resume=False,n=n,cell=j,key=off,elapsed=perf_counter()-t0,paths=m['paths'],unresolved=m['uncertain'],
                hits=m['contacts'],focal=int(z['out_persistence'].sum()),process_mb=memory,pid=os.getpid())
def prepare(plan):
    folder=CM/plan['group'];folder.mkdir(parents=True,exist_ok=True);f=folder/'design.json'
    if f.exists():assert json.loads(json.dumps(plan))==get(f)
    else:put(f,plan)
    return folder,sha(f)
def submit(plan,maxjobs=16,device=False):
    folder,sig=prepare(plan)
    batch=plan['width'];size=plan['n']
    assert size%batch==0
    jobs=[(plan['group'],sig,j,c,batch,off,device) for off in range(0,size,batch) for j,c in enumerate(plan['cells'])]
    if not device:kernels_cm(24,64,8,False,True,False)
    all_rows=[]
    with Meter(2.) as met:
        met.active=plan['group']
        def completed(row):
            all_rows.append(row)
            t=len(all_rows)
            if (t<=5 or t%20==0 or t==len(jobs)):
                print(plan['group'],t,len(jobs),row['cell'],row['key'],round(row['elapsed'],2),row.get('paths'),round(perf_counter()-met.t,2),
                         round(psutil.virtual_memory().available/2**30,2),flush=True)
        if device:
            for job in jobs:completed(worker(job))
        else:
            with ProcessPoolExecutor(max_workers=maxjobs,initializer=initialize) as pool:
                handles=[pool.submit(worker,z) for z in jobs]
                for f in as_completed(handles):
                    if f.exception():
                        for x in handles:x.cancel()
                        f.result()
                    completed(f.result())
    fresh=[u for u in all_rows if not u['resume']]
    if fresh:
        name=met.stamp.replace(':','-')
        dump(folder/(name+'_timing.csv'),fresh)
        if met.records:dump(folder/(name+'_host.csv'),met.records)
        put(folder/(name+'_performance.json'),dict(jobs=len(jobs),new=len(fresh),elapsed=met.duration,host=met.stats(),
            backend='cuda' if device else 'cpu',capacity=maxjobs,used_workers=len({q['pid'] for q in fresh}),
            device=model() if device else None,starts=sum(q['n'] for q in fresh),paths=sum(q['paths'] for q in fresh)))
    print('CM end',len(jobs),len(fresh),flush=True)