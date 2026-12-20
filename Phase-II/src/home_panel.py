"""BQ7. Reciprocal host pairs, armoured by identity checks on the complete transplanted samples."""
from windows_apex import *
from founder_panel import digest
from resident import RECENT,OBSERVE
import json
HOME=BH/'home'
SAMPLE_KEY=67418243
PAIRWIDTH=256
BLOCKS={'size':[0],'structure':list(range(1,17)),'sensing':[17,18,19,20,24],'decision':[21,22,23,25]}
assert sorted(sum(BLOCKS.values(),[]))==list(range(26))
SCENARIOS=dict(paired={},reset={'clean':True},reverse={'reverse':True},second={'again':True},
      larger={'count':24},short={'prep':16},mid={'prep':64},unbiased={'early':2.},no_change={'mut':0.},
      smooth={'account':2.},wind={'regime':'wind'},plentiful={'food':'usual'},small={'mass':.58},
      identical={'mut':0.,'spread':0.})
def plan(group):
    if group=='core':
        labels=['paired','reset'];policies=['whole','never','off','shuffle'];n=1024
    elif group=='swaps':
        labels=['paired'];policies=['whole'];n=1024
    elif group=='additional':
        labels=list(SCENARIOS)[2:];policies=['whole','never'];n=256
    else:raise KeyError(group)
    subset=list(range(16)) if group=='swaps' else [-1,15,0]
    design=[]
    for name,pol,q in product(labels,policies,subset):
        design.append(dict(assay=name,policy=pol,mask=q,origin='local' if q<0 else 'foreign' if q==15 else 'naive' if q==0 else 'mix'))
    return dict(group=group,rep=n,width=PAIRWIDTH,cells=design,arms=policies,conditions=labels,sample=SAMPLE_KEY,
          blocks=BLOCKS,settings=SCENARIOS,ticks=OBSERVE,history=RECENT,columns=ALL,genes=AG,regions=list(KEYS),
          rng=61+['core','swaps','additional'].index(group))
def definition(group,name):
    v=SCENARIOS[name]
    q={k:v[k] for k in v if k not in ('again','reverse','clean','prep','count')}
    return q|dict(block=plan(group)['rng'],label=name,arm='whole',sequence='cycle')
def donor(s,group,name,off,n):
    assert n%2==0 and off%2==0
    t=perf_counter();c=s.cap
    args=definition(group,name)
    rule=SCENARIOS[name]
    age=rule.get('prep',132);target=rule.get('count',6)
    w=[replace(k,start='plains') for k in worlds(args,off,n,True)]
    configured(s,w);s.span=(0,264)
    times=np.unique([0,age//2,age-1])
    r=s.run(times,finish=age);q=r['qc']
    counts=r['terminal'][:,:,0]
    pop=s.host(s.pool[:,:c]).reshape(n,-1,NG)
    keep=np.arange(c)[None,None,:]<counts[:,:,None]
    live=counts.sum(1);valid=live>=target
    included=valid&valid[np.arange(n)^1]
    take=np.zeros((n,target,NG),'f8')
    who=np.full((n,target),-1,'i4')
    for i in range(n):
        if not included[i]:continue
        h=np.random.Generator(np.random.Philox([SAMPLE_KEY,args['block'],off+i]))
        ix=h.permutation(np.flatnonzero(keep[i].ravel()))[:target]
        if rule.get('reverse'):ix=ix[::-1]
        take[i]=pop[i,ix]
        who[i]=ix
    h=dict(name=name,offset=off,n=n,pre_key=w[0].seed,prepared=age,target=target,eligible=int(sum(included)),
         max_err=q[...,7:12].max((0,1,2)).tolist(),breeders=q[...,:4].sum((0,1,2)).tolist(),
         duration=perf_counter()-t,stock=digest(take),counts=digest(r['terminal']),ticks=times.tolist())
    saved=dict(eligible=included,stock=take,addresses=who,initial=r['terminal'].astype('u2'),
          prior=count_all(r),history=r['snapshot'][:,:,:, [FIELDS[k] for k in RECENT]].sum(2))
    return dict(sites=s.pop[:,:,1:].copy(),residents=s.pool[:,c:].copy(),stock=take,eligible=included),saved,h
def insert(s,group,row,source,off,n):
    xp=s.xp;name=row['assay'];setup=SCENARIOS[name];c=s.cap
    count=setup.get('count',6)
    x=definition(group,name)|dict(arm=row['policy'],ninit=count)
    shift=50000 if setup.get('again') else 0
    seed=init(s,x,off+shift,n)
    allowed=source['eligible']
    if not setup.get('clean'):
        s.pool[:,c:]=source['residents']
        s.pop[:,:,1:]=source['sites']
    s.pop[:,0,0]=xp.asarray(allowed,dtype='u4')*count
    # Parent labels refer to sampled animals. A and B are adjacent, swaps within a pair only.
    actual=source['stock']
    k=row['mask']
    if k<0:take=actual.copy()
    else:
        take=s.host(s.pool[::s.d,:count]).copy()
        take[~allowed]=0.
        if k>0:
            opposite=actual[np.arange(n)^1]
            for j,cols in enumerate(BLOCKS.values()):
                if (k>>j)&1:take[:,:,cols]=opposite[:,:,cols]
    s.pool[::s.d,:count]=xp.asarray(take)
    assert not xp.any(s.pool[::s.d,count:c])
    return seed,take
def expected_first(s):
    # Recruitment probability has a discrete midpoint grid. Reconstruct the
    # conditional expectation from the actual integer votes at the first intervention.
    q=s.host(s.fert).reshape(s.w,s.d,4)[:,:,0].astype('f8')
    a=s.host(s.road[0]).reshape(s.w,s.d,s.d)
    mass=np.zeros_like(q)
    for i in range(s.d):mass+=q[:,i,None]*a[:,i]
    p=1.-np.exp(-mass/(16384.*s.cap))
    scale=8388608.
    v=np.ceil(scale*p-.5)/scale
    assert np.max(abs(v-p))<.5001/scale
    margins=abs(scale*p-.5-np.rint(scale*p-.5))
    return np.column_stack([v.sum(1)*s.cap,p.sum(1)*s.cap,q.sum(1)/16384.,margins.min(1)])
def simulate(s,group,row,data,off,n):
    t=perf_counter()
    key,take=insert(s,group,row,data,off,n)
    first=[]
    def field(z):
        if z.index==0:first.append(expected_first(z))
    results=s.run(OBSERVE,keep=True,visit=field)
    q=results['qc'];end=results['terminal'];active=data['eligible']
    subset=np.array([FIELDS[k] for k in RECENT])
    record=results['snapshot'][:,:,:,subset].sum(2).transpose(1,0,2)
    pos=record[:,0,RECENT.index('focal.n')]
    assert np.array_equal(pos,active*take.shape[1])
    outcome=count_all(results)
    assert not outcome[~active,:,0].any()
    assert np.array_equal(end.sum(1),outcome[:,-1])
    assert (first[0][:,3]>1.e-7).all()
    out=dict(counts=outcome,expected=first[0],trend=record.astype('f4'),opening=record[:,0],
             close=record[:,-1],regional=end.astype('u2'),sample=take.mean(1))
    if not SCENARIOS[row['assay']].get('clean'):
        np.testing.assert_array_equal(outcome[:,0,1:],s.host(data['sites']).sum(1))
    meta=dict(row=row,offset=off,n=n,key=key,genotype=digest(take),max_err=q[...,7:12].max((0,1,2)).tolist(),
       breeders=q[...,:4].sum((0,1,2)).tolist(),seconds=perf_counter()-t,age=264,count=take.shape[1])
    return out,meta
def home_file(path,j,offset):return path/f'c{j:03d}_{offset:04d}.npz'
def run(group):
    path=HOME/group;path.mkdir(parents=True,exist_ok=True)
    book=plan(group)
    f=path/'plan.json'
    if f.exists():assert get(f)==book
    else:put(f,book)
    h=sha(f);s=None;job=None;start=perf_counter();counter=0;n=2*book['width']
    total=2*book['rep']*len(book['cells'])
    with Meter(.7) as log,ThreadPoolExecutor(1) as pool:
        for offset in range(0,2*book['rep'],n):
            cache=None;last=None
            for j,row in enumerate(book['cells']):
                name=row['assay'];p=home_file(path,j,offset)
                counter+=n
                if p.exists() and p.with_suffix('.json').exists():
                    q=get(p.with_suffix('.json'));assert sha(p)==q['sha'] and q['design']==h and q['row']==row
                    continue
                if s is None:s=Expression()
                # The core reset and resident tests have identical prehistories.
                token=name if group=='additional' else 'shared'
                if last!=token:
                    cache=None;log.active='prepare'
                    cache,save,k=donor(s,group,name,offset,n)
                    prior=path/f'prior_{token}_{offset:04d}.npz'
                    if prior.exists() and prior.with_suffix('.json').exists():
                        target=get(prior.with_suffix('.json'))
                        assert target['stock']==k['stock'] and sha(prior)==target['sha']
                    else:checkpointer(prior,k|dict(design=h),save)
                    last=token
                log.active=p.stem
                y,m=simulate(s,group,row,cache,offset,n);m.update(design=h,cell=j)
                if job:job.result()
                job=pool.submit(checkpointer,p,m,y)
                if j%3==0 or counter==total:
                    print(group,counter,total,name,row['policy'],row['origin'],row['mask'],round(m['seconds'],2),
                         round(perf_counter()-start,1),flush=True)
                    if log.records:dump(path/('gpu_'+log.stamp.replace(':','-')+'.csv'),log.records)
        if job:job.result()
    put(path/('run_'+log.stamp.replace(':','-')+'.json'),dict(device=model(),stats=log.stats()))
if __name__=='__main__':run('core');run('swaps');run('additional')
