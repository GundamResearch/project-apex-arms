"""BQ6 independent development experiments with controls for cue accuracy."""
from reaction import *
import json
MEAS=sorted(set(TICKS + PREVIEW))
NKEY=1024
EXTRA=256
SALT6=1398164055
def define(g):
    label=dict(rule='standard',stage='all',herb=True,rival='evolving',early=0.,rate=.0015,sd=.145,ceiling=3.5,
        standing=True,pulse=False,disp=.04,mindcost=1.,scale=1.,social=1.,neutral=0.,food='thin',n_start=40)
    for i,k in enumerate(['stable','wind','mosaic']):
        base=label|dict(pattern=k,block=i+(g=='extra')*16)
        if g=='main':
            for tag in (['static','hidden','density','exact','rival','prey','heavy','coin']+(['climate','scrambled'] if k=='mosaic' else [])):
                yield base|dict(policy=tag)
        elif g=='extra':
            for name,item in dict(denovo=dict(standing=False),slow=dict(sd=.052),fast=dict(sd=.32),
                paid=dict(rate=.009),free=dict(rate=0.),mean_mind=dict(early=1.),mean_all=dict(early=2.),
                dispersal=dict(disp=.16),wave=dict(pulse=True),fixed=dict(herb=False,rival='fixed'),
                drift=dict(neutral=1.),intercepts=dict(stage='fixedmind'),body=dict(stage='base'),
                mindcost=dict(mindcost=.5),nosocial=dict(social=0.),tiny=dict(n_start=6),
                feed=dict(food='usual'),limit=dict(ceiling=1.2),open=dict(ceiling=6.)).items():
                if k=='wind' and name not in ('drift','fixed','free','paid','wave','mean_all','tiny'):continue
                for tag in (['density','static','coin']+(['climate','scrambled'] if k=='mosaic' else [])):
                    yield base|item|dict(rule=name,policy=tag)
        else:raise ValueError(g)
def initial(h,offset,n):
    c=h['policy'];regime=h['pattern']
    p=FOOD[h['food']]|INFO['stable' if regime=='mosaic' else regime]|dict(account=1.,
           action=float(CUES.index('zero' if c in ('static','hidden') else c)),
           niche=2. if h['pattern']=='mosaic' else 1.,assort=h['rate'] if c not in ('static','hidden') else 0.,
           kill=float(h['standing']),disp=h['disp'],early=h['early'],mindcost=h['mindcost'],
           neutral=h['neutral'],social=h['social'])
    seed=SALT6+100000*h['block']+offset
    return [spec(seed=seed+i,competitor=h['rival'],stage=h['stage'],prey=h['herb'],controls=p) for i in range(n)]
def configure(s,hs,n,offset=0):
    worlds=[a for h in hs for a in initial(h,offset,n)]
    s.allocate(worlds)
    tab=s.host(s.recipe)
    for j,h in enumerate(hs):
        w=slice(j*n,(j+1)*n)
        sd=0. if h['policy']=='static' else h['sd']
        limit=h['ceiling']
        tab[w,0,26:]=[[0.,-limit,limit,sd]]*2
        s.pop[w,0,0]=h['n_start']
    s.recipe=s.xp.asarray(tab)
    s.pulse=hs[0]['pulse']
    assert all(a['pulse']==s.pulse for a in hs)
    s.start()
    return worlds
def sample(s,h,n,offset):
    t=perf_counter()
    worlds=configure(s,h,n,offset)
    z=s.run(MEAS,keep=True,visit=(ep:=Endpoints(s)))
    cost=perf_counter()-t
    out,checks=account_all(s,z)
    q=z['qc'];y=s.response();b=s.births()
    assert np.isfinite(q).all() and np.isfinite(y).all() and np.isfinite(b).all()
    np.testing.assert_array_equal(y[:,:,-1],q[...,0].sum(2))
    np.testing.assert_allclose(b[...,0],b[...,1],rtol=0.,atol=3.1e-5)
    g=z['genes'][:,:,:s.cap,26:]
    live=np.arange(s.cap)<z['terminal'][:,:,0,None]
    normalized=np.array([h0['ceiling'] for h0 in h for _ in range(n)])[:,None,None,None]
    assert (abs(g)<=normalized+1.e-12).all()
    windows=np.stack([(live[...,None]&(abs(g)>=.95*normalized)).sum((1,2)),(live[...,None]&(g>0.)).sum((1,2))],2)
    metrics=trim(s,z,[FIELDS[k] for k in TRAJECTORY])|out|dict(derived=ep.out,projection=b,
        biology=y[MEAS].transpose(1,0,2),walls=windows,limits=[p['ceiling'] for p in h])
    for i,task in enumerate(h):
        sub=slice(i*n,(i+1)*n)
        if task['policy'] in ('static','hidden'):
            np.testing.assert_array_equal(b[sub,:,:,0],np.repeat(b[sub,:,2:3,0],3,axis=2))
            np.testing.assert_array_equal(y[:,sub,:2],y[:,sub,3:5])
    rec=dict(n=len(worlds),rep=n,first=[a.seed for a in worlds[::n]],max_err=q[...,7:12].max((0,1,2)).tolist(),
       breeders=q[...,:4].sum((0,1,2)).tolist(),gpu_s=cost,all_s=perf_counter()-t,sensitivity=2*int(q[PREVIEW,:,:,:2].sum())*24,
       checks=checks,steps=s.steps,turns=s.turns,capacity=s.cap,first_key=offset)
    return metrics,rec
def run(g):
    folder=BQ6/g;folder.mkdir(exist_ok=True,parents=True)
    h=list(define(g));n=NKEY if g=='main' else EXTRA
    design=dict(cells=[dict(cell=i,label=q) for i,q in enumerate(h)],regions=KEYS,history=TRAJECTORY,ticks=MEAS,columns=ALL,
        coordinates=AXES,derived=Endpoints.names,cuts=CUTS.tolist(),effects=TXNAMES,fate=FATES,bounds=EDGES,
        expression=FIELDS0,intervention=PREVIEW,arms=ACTIONS,rep=n,cues=CUES,origin=SALT6)
    book=folder/'plan.json'
    if book.exists():assert get(book)==json.loads(json.dumps(design))
    else:put(book,design)
    sig=sha(book);start=perf_counter()
    with Meter(.75) as log,ThreadPoolExecutor(1) as pool:
        job=None;s=None
        for j,a in enumerate(h):
            f=folder/f'p{j:04d}.npz';m=f.with_suffix('.json')
            if f.exists() and m.exists():
                info=get(m);assert info['design']==sig and info['sha']==sha(f) and info['cells']==[j]
                continue
            if s is None:s=Plastic()
            log.active=f.stem
            chunks=[];records=[]
            for i in range(0,n,512):
                vals,rec=sample(s,[a],min(512,n),i)
                chunks.append(vals);records.append(rec)
            meta=dict(cells=[j],n=n,rep=n,design=sig,steps=s.steps,turns=s.turns,capacity=s.cap,headers=records,
                      max_err=np.max([r['max_err'] for r in records],0).tolist(),
                      breeders=np.sum([r['breeders'] for r in records],0).tolist(),gpu_s=sum(r['gpu_s'] for r in records),
                      feedback=sum(r['sensitivity'] for r in records))
            post={k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
            if job:job.result()
            job=pool.submit(checkpointer,f,meta,post)
            if g=='main' or j%4==0 or j+1==len(h):
                print(g,j+1,len(h),a['pattern'],a['rule'],a['policy'],round(meta['gpu_s'],3),round(perf_counter()-start,1),flush=True)
                if log.records:dump(folder/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
        if job:job.result()
        if log.records:dump(folder/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(folder/('device_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
if __name__=='__main__':run('main');run('extra')
