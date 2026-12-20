"""AH. Fixed nominal exposure, old-Earth texture and matched projection control.
Every task can resume at an atomic block checkpoint. No background service.
"""
from epoch import *
from concurrent.futures import ProcessPoolExecutor
import random
from io_apex import dump
CASES=('nominal','local_down','local_up','stage_down','stage_up')
PLANS=('plus_order','plus_reverse','plus_inside','minus_order','minus_reverse')
@lru_cache(maxsize=1)
def cases():
    z=[Epoch(name=key) for key in CASES]
    z.extend(Epoch(name=key,interval='reptile_step',n=32) for key in CASES)
    for f,n in [(.25,16),(.50,32),(.875,32),(.95,16)]:z.append(Epoch(f=f,n=n))
    z.extend(Epoch(profile=tag,n=24) for tag in PLANS)
    z.extend(Epoch(name=name,profile=tag,n=16) for name in CASES[1:3] for tag in PLANS[:2])
    z.extend(Epoch(profile=tag,n=16,interval='reptile_step') for tag in PLANS[:3])
    z.extend(Epoch(rate=v,n=24) for v in (.0001,.01))
    for i in [0,1,2,3,4,10,11,12,13,14,15,len(z)-1]:
        c=z[i];z.append(replace(c,project=True,n=16))
    return z
def key(c):
    """Share streams between an intervention and its projection control."""
    return [replace(t,n=0,project=False) for t in cases()].index(replace(c,n=0,project=False))
@lru_cache(maxsize=4)
def setup(c):
    sim=model(c.name,c.project)
    pre=model('nominal',False)
    n=c.length();kernel=c.prep()
    ts=[int(i) for i in np.rint(np.linspace(n/8,n,8))]
    return sim,pre,kernel,n,np.array(ts,dtype=np.int64),c.rule()
def name(i,r):
    f=DEST/f'age_{i:02d}_{r:03d}'
    return f.with_suffix('.npz'),f.with_suffix('.json')
def fresh(c,r):
    sim,pre,k,n,ts,rule=setup(c)
    p=initial(pre,c,r)
    return dict(bodies=p.bodies,sex=p.sex,additive=p.additive,food=p.R,
        history=np.full((TILES,8,len(OBS)),np.nan),totals=np.zeros((TILES,len(TOTAL))),
        head=np.full((5,len(OBS)),np.nan),block=np.zeros((TILES,6),dtype=np.int64))
def check(i,r,fn,mt):
    if not (mt.exists() and fn.exists()):return 0,None
    y=get(mt)
    if sha(fn)!=y['hash']:return 0,None
    if y['case']!=i or y['replicate']!=r:raise ValueError('wrong checkpoint')
    return y['through'],y
def save(path,metadata,parts,info):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as h:np.savez_compressed(h,**parts)
    tmp.replace(path)
    put(metadata,dict(**info,hash=sha(path),time=utc()))
def task(arg):
    i,r=arg
    fn,mt=name(i,r)
    previous,meta=check(i,r,fn,mt)
    if previous==TILES:return
    start=perf_counter()
    c=cases()[i]
    sim,pre,k,n,ts,rule=setup(c)
    code=key(c)
    if not previous:
        state=fresh(c,r);time0=0.
    else:
        with np.load(fn) as data:state={t:data[t].copy() for t in data.files}
        time0=meta['elapsed']
    p=Patch(state['bodies'],state['food'],state['additive'],state['sex'])
    totals=state['totals']
    for j in range(previous,TILES):
        if p.n==0:
            state['history'][j:,:,0]=0.
            break
        off=int(j==0)
        base=0;z0=None
        schedule=np.repeat(k[j,None],n,axis=0)
        if off:
            z0=pre.travel(p,schedule[:1],[1],100,make_seed(SEED,r,1),rule)
            p=z0.end;base=z0.work
            state['head'][0,:]=z0.obs[-1,OBS]
            stats0=pre.dll.log.copy()
            times,ii=np.unique(np.r_[10,100,1000,4480,ts],return_inverse=True)
        else:times=ts
        z=sim.travel(p,schedule[off:],times-off,100,make_seed(SEED,r,2,code,j),rule)
        p=z.end
        if off:
            state['head'][1:]=z.obs[ii[:4]][:,OBS]
            state['history'][j]=z.obs[ii[4:]][:,OBS]
        else:state['history'][j]=z.obs[:,OBS]
        t=sim.dll.log.copy()
        if off:
            t[:11]+=stats0[:11]
            t[11]=min(t[11],stats0[11]);t[12]=max(t[12],stats0[12])
            t[13:20]+=stats0[13:20]
            t[20:]=np.where(stats0[20:]>0,stats0[20:],np.where(t[20:]>0,t[20:]+1,t[20:]))
        t[20:]=np.where(t[20:]>0,t[20:]+n*j,0)
        totals[j]=t
        loss=n*j+off+z.extinct if z.extinct>=0 else -1
        reproduction=n*j+off+z.reproductive_loss if z.reproductive_loss>=0 else -1
        minimum=min(z.minimum,z0.minimum) if off else z.minimum
        state['block'][j]=[off+z.cycles,base+z.work,loss,reproduction,minimum,p.n]
        assert t[0]==z.cycles+off-int(loss>=0)
        assert t[1]==t[13]
        assert t[13]==base+z.work-(60 if j==0 else int(state['block'][j-1,-1]))+p.n
        if p.n>0 and (j+1)%12==0 and j+1<TILES:
            state.update(bodies=p.bodies,food=p.R,additive=p.additive,sex=p.sex)
            save(fn,mt,state,dict(case=i,replicate=r,elapsed=perf_counter()-start+time0,through=j+1))
    state.update(bodies=p.bodies,food=p.R,additive=p.additive,sex=p.sex)
    if p.n:
        y=state['history'][-1,-1,:]
        np.testing.assert_allclose(p.bodies.mean(0),y[1:4],atol=2.e-14)
    # The final state includes the numerical components for restart.
    save(fn,mt,state,dict(case=i,replicate=r,elapsed=perf_counter()-start+time0,through=TILES))
def jobs():
    # Interleave all pairs and clocks early. Long runs first inside each band.
    ex=[(i,r) for i,c in enumerate(cases()) for r in range(c.n)]
    rng=random.Random(SEED)
    rng.shuffle(ex)
    return sorted(ex,key=lambda item:item[1]//16)
def asplan():
    return dict(cases=[dict(**asdict(c),bin_steps=c.length(),stream=key(c)) for c in cases()],seed=SEED,
        outputs=MEAS,totals=TOTAL,blocks=['updates','work','extinction','mate_loss','minimum','end_N'],
        head_steps=[1,10,100,1000,4480],windows=TILES,branch_count=sum(c.n for c in cases()),
        max_updates=sum(c.n*c.length()*TILES for c in cases()),generations=calendar(),founding_draws=max(c.n for c in cases()))
def start():
    DEST.mkdir(exist_ok=True)
    c=cases();index=asplan()
    if 'plan' in sys.argv:
        print({k:v for k,v in index.items() if k in ['branch_count','max_updates','founding_draws']})
        print(index['cases'][-1]);return
    put(DEST/'plan.json',index)
    n=int(os.getenv('APEX_JOBS',16))
    for variant in (True,False):clock_lib(variant,has_simd())
    direct_lib(has_simd());hidden_lib(has_simd());addon(has_simd());lib(has_simd())
    from concurrent.futures import as_completed
    tid=perf_counter()
    queue=jobs()
    with ProcessPoolExecutor(n) as pool:
        fs=[pool.submit(task,item) for item in queue]
        for j,f in enumerate(as_completed(fs),1):
            f.result()
            if j==1 or j%4==0 or j==len(fs):print(j,len(fs),round(perf_counter()-tid,1),flush=True)
    put(DEST/'clock.json',dict(wall=perf_counter()-tid,workers=n,done=utc()))
if __name__=='__main__':start()
