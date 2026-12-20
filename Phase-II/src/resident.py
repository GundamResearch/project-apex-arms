"""BQ5. Transplant resident guild phenotypes by whole and split blocks at equal census."""
from windows_apex import *
from founder_panel import digest
import json
SITE=BH/'resident'
ATTR=['prey_mass','prey_rest','rival_mass','rival_rest']
RECENT=['focal.'+a for a in ('n','kg_body','arm','flex','learn','retain','social','carrion','neural','seen','matched','large','pursue','intercept','kill','held','kg','smallkg','fresh','shared','work','need','fitness','injury','dental','ratio')]
RECENT+=['rival.'+k for k in ('n','kg_body','fresh','shared','fitness','arm','flex','prefer','large','detour','learn','carrion','kill')]
RECENT+=[u+'.'+k for u in ('grazer','browser') for k in ('n','kg_body','armor','vigil','escape','diet','survival','hits','birth')]
RECENT+=['food.'+k for k in ('grass','woods','removed','fresh','edible','lost','scav','small','large')]
MODES=dict(initial=dict(),short=dict(duration=16),mid=dict(duration=64),long=dict(duration=200),
    moderate=dict(early=2.),smooth=dict(account=2.),smaller=dict(ceiling=1.),frozen=dict(mut=0.),
    unchanged=dict(ev=False),fluctuating=dict(regime='wind'),fertile=dict(food='usual'))
SIZE=384
OBSERVE=sorted(set([0,1,2,3,5,7,11,15,23,31,47,63,79,131,199,231,263]))
def setting(label):
    code=MODES[label]
    values=dict(label=label,arm='whole',block=42+int(label!='initial'),sequence='cycle')
    exo={k:v for k,v in code.items() if k not in ('ev','ceiling','duration')}
    return values|exo
def schedule(group):
    if group=='main':return ['initial'],1536,list(range(16))
    if group=='robust':return list(MODES.keys())[1:],384,[0,1,2,3,4,8,12,15]
    raise ValueError(group)
def prepare(s,x,label,off,n,early):
    special=MODES[label]
    w=worlds(x,off,n,early)
    if special.get('ev',True)==False:
        w=[replace(v,prey=False,competitor='fixed') for v in w]
    if 'ceiling' in special:w=[replace(v,variant='pwall+narrow') for v in w]
    configured(s,w)
    s.span=period(x['arm'])
    dur=special.get('duration',132)
    # In preparation steps 0..dur-1 use their original windows.
    # The follow-up always runs 264 updates starting at window 132.
    if not early:
        for key in ('env','road'):
            c=getattr(s,key)
            setattr(s,key,s.xp.ascontiguousarray(s.xp.roll(c,-132,axis=0)))
    return w[0].seed,dur
def prior(s,label,off,n):
    x=setting(label)
    seed,age=prepare(s,x,label,off,n,True)
    times=np.unique([0,age//2,age-1])
    r=s.run(times,finish=age)
    assert r['terminal'][:,:,0].sum()==0
    q=r['qc']
    h=dict(seed=seed,duration=age,ticks=times.tolist(),max_err=q[...,7:12].max((0,1,2)).tolist(),
       breeders=q[...,:4].sum((0,1,2)).tolist(),offset=off,checksum=digest(r['terminal']))
    out=dict(start=r['terminal'].astype('u2'),past=count_all(r),profile=r['snapshot'][:,:,:, [FIELDS[k] for k in RECENT]].sum(2))
    return (s.pop.copy(),s.pool[:,s.cap:].copy()),out,h
def insert(s,label,k,arm,pre,off,n):
    x=setting(label)|dict(arm=arm)
    seed,_=prepare(s,x,label,off,n,False)
    c=s.cap
    s.pop[:,:,1:]=pre[0][:,:,1:]
    s.call('start_life',s.z*6*c,s.recipe,s.pop,s.seeds,s.params,s.pool)
    # Relative to the resident-only buffer. The contribution of an extinct
    # group remains exactly zero, including its vacant positions.
    resident=s.pool[:,c:]
    for bit,rows,seq in [(0,slice(c,None),slice(1)),(1,slice(c,None),slice(1,5)),(2,slice(c),slice(1)),(3,slice(c),slice(1,None))]:
        if (k>>bit)&1:resident[:,rows,seq]=pre[1][:,rows,seq]
    return seed
def calculate(s,label,k,arm,pre,off,n):
    t=perf_counter()
    seed=insert(s,label,k,arm,pre,off,n)
    founder=s.host(s.pool[::s.d,:40])
    r=s.run(OBSERVE,keep=True)
    elapsed=perf_counter()-t
    out=trim(s,r,[FIELDS[v] for v in RECENT])
    out.update(count=count_all(r),initial=r['snapshot'][0].sum(1))
    q=r['qc']
    assert (out['count'][:,0,0]==40).all()
    np.testing.assert_array_equal(out['count'][:,0,1:],s.host(pre[0])[:,:,1:].sum(1))
    rec=dict(label=label,subset=k,arm=arm,n=n,offset=off,seed=seed,founder=digest(founder),steps=264,turns=24,cap=64,
        gpu_s=elapsed,elapsed=perf_counter()-t,max_err=q[...,7:12].max((0,1,2)).tolist(),
        breeders=q[...,:4].sum((0,1,2)).tolist())
    return out,rec
def run(g):
    folder=SITE/g;folder.mkdir(exist_ok=True,parents=True)
    names,n,sets=schedule(g)
    options=['whole','never']
    plan=dict(labels=names,config=MODES,design=ATTR,rep=n,sets=sets,arms=options,history=RECENT,ticks=OBSERVE,
          columns=ALL,width=SIZE,regions=KEYS,keys={u:setting(u) for u in names})
    f=folder/'plan.json'
    if f.exists():assert get(f)==json.loads(json.dumps(plan))
    else:put(f,plan)
    sig=sha(f);total=len(names)*len(sets)*n*len(options)
    s=None;t=perf_counter();count=0
    with Meter(.8) as log,ThreadPoolExecutor(1) as pool:
        job=None
        for name,off in product(names,range(0,n,SIZE)):
            data=None
            for k,pol in product(sets,options):
                p=folder/f'{name}_{off:04d}_{k:02d}_{pol}.npz';m=p.with_suffix('.json')
                count+=SIZE
                if m.is_file() and p.is_file():
                    a=get(m);assert a['sha']==sha(p) and a['design']==sig
                    continue
                if s is None:s=Expression()
                if data is None:
                    log.active='prior';data,o,a=prior(s,name,off,SIZE);a.update(design=sig)
                    checkpointer(folder/f'prior_{name}_{off:04d}.npz',a,o)
                log.active=p.stem
                out,q=calculate(s,name,k,pol,data,off,SIZE)
                q.update(design=sig)
                if job:job.result()
                job=pool.submit(checkpointer,p,q,out)
                if count%(4*SIZE)==SIZE or count==total:
                    print(g,count,total,name,k,pol,round(q['gpu_s'],3),round(perf_counter()-t,1),flush=True)
                    if log.records:dump(folder/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
            del data
        if job:job.result()
        if log.records:dump(folder/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(folder/('device_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
if __name__=='__main__':run('main');run('robust')
