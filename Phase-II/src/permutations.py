"""All balanced eight-interval histories. Record starts as the units of replication."""
from individual import *
from design import designs
from turnover import schedule
from concurrent.futures import ProcessPoolExecutor,as_completed
import itertools,time,sys
from scipy.stats import binomtest
R=OUT/'orders'
SEED=73005377
STYLES=('ends','partial','log')
TRANSMISSION=('clone','midparent','assorted','mosaic')
SHAPE=(33,17,17)
SIZE=100
F=.735
N=1024
SPLIT=256
BATCH=32
T=np.r_[np.arange(0,561,70),600,720].astype(np.int32)
IX=[0,1,2,3,4,5,6,9,10,11,12]
ORDERS=[''.join('L' if j in z else 's' for j in range(8)) for z in itertools.combinations(range(8),4)]
def signature(v,k):
    if k=='runs':
        return v[0],v[-1],tuple(sorted((a,len(list(b))) for a,b in itertools.groupby(v)))
    return v[:k],v[-k:],tuple(sorted(v[j:j+k+1] for j in range(len(v)-k)))
def matches(k):
    if k==0:return [(0,len(ORDERS)-1)]
    return [(i,j) for i,j in itertools.combinations(range(len(ORDERS)),2) if signature(ORDERS[i],k)==signature(ORDERS[j],k)]
def seed(style,kind,u,j):
    return make_seed(SEED,STYLES.index(style),TRANSMISSION.index(kind),u,j)
@lru_cache(maxsize=1)
def resources_for(style):
    sim=Individuals(BASELINE,designs()[style],SHAPE)
    pre,a,b=schedule(sim,F,70,h=160)
    lut={'L':a[:70],'s':b[:70]}
    arms=[np.concatenate([*(lut[k] for k in v),a[140:]]) for v in ORDERS]
    for x in arms:np.testing.assert_array_equal(np.sort(x,axis=0),np.sort(arms[0],axis=0))
    return sim,pre,arms
def start(style,kind,u,record=False):
    sim,pre,arms=resources_for(style)
    z=sim.initial(SIZE,seed(style,kind,u,0))
    return sim.travel(z,pre,np.arange(101) if record else [100],SIZE,seed(style,kind,u,1),MODELS[kind],record)
def branch(style,kind,u,q,i,record=False):
    sim,pre,arms=resources_for(style)
    return sim.travel(q.end,arms[i],np.arange(721) if record else T,SIZE,seed(style,kind,u,2+i),MODELS[kind],record)
def dest(style,kind,b):
    return R/f'{style}_{kind}_{b:04d}.npz'
def compute(arg):
    style,kind,b=arg
    file=dest(*arg)
    info=file.with_suffix('.json')
    if file.exists() and info.exists() and get(info)['sha256']==sha(file):return
    t=time.perf_counter()
    summaries=np.empty((BATCH,len(ORDERS),len(T),len(IX)),np.float32)
    losses=np.empty((BATCH,len(ORDERS)),np.int16)
    stats=np.empty((BATCH,len(ORDERS)+1,4),np.int64)
    def ledger(q,l):return [q.extinct,q.min_N,q.work,l if q.extinct<0 else q.extinct]
    for j in range(BATCH):
        u=j+b
        q=start(style,kind,u)
        stats[j,0]=ledger(q,100)
        for i in range(len(ORDERS)):
            r=branch(style,kind,u,q,i)
            summaries[j,i]=r.obs[:,IX]
            losses[j,i]=r.extinct
            stats[j,i+1]=ledger(r,720)
        np.testing.assert_array_equal(summaries[j,:,0,0],len(q.end.bodies))
    assert np.array_equal(losses<0,summaries[:,:,-1,0]>0)
    with file.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,obs=summaries,loss=losses,stats=stats)
    file.with_suffix('.tmp').replace(file)
    put(info,dict(style=style,kind=kind,first=b,n=BATCH,share=int((stats[:,0,0]<0).sum()),work=int(stats[:,:,2].sum()),
        updates=int(stats[:,:,3].sum()),completed=utc(),elapsed=time.perf_counter()-t,sha256=sha(file)))
def plan():
    return [(style,kind,b) for style in STYLES for b in range(0,N,BATCH) for kind in TRANSMISSION]
def run():
    t=time.perf_counter()
    lib(has_simd())
    R.mkdir(exist_ok=True,parents=True)
    put(R/'protocol.json',dict(seed=SEED,styles=STYLES,rules=TRANSMISSION,orders=ORDERS,table=SHAPE,scale=SIZE,
        f=F,N=N,discovery=SPLIT,batch=BATCH,times=T.tolist(),columns=[COLUMNS[i] for i in IX],stats=['extinct','min_N','work','updates'],
        convention='One preparation state followed by 70 independent arms. All reactions in FP64. Only the saved descriptive snapshots use FP32.'))
    alljobs=plan()
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',14))) as pool:
        results=[pool.submit(compute,g) for g in alljobs]
        for j,v in enumerate(as_completed(results)):
            v.result()
            if j%8==0 or j+1==len(results):print(j+1,len(results),round(time.perf_counter()-t,2),flush=True)
    put(R/'runtime.json',dict(completed=utc(),elapsed=time.perf_counter()-t,jobs=len(alljobs)))
def read(style,kind):
    v=[];z=[];s=[]
    for b in range(0,N,BATCH):
        path=dest(style,kind,b)
        assert get(path.with_suffix('.json'))['sha256']==sha(path)
        with np.load(path) as g:v.append(g['obs']);z.append(g['loss']);s.append(g['stats'])
    return np.concatenate(v).astype('f8'),np.concatenate(z),np.concatenate(s)
def choose(allowed,s):
    a=s.mean(axis=0)
    i,j=max(allowed,key=lambda pair:abs(a[pair[0]]-a[pair[1]]))
    if a[i]<a[j]:i,j=j,i
    return int(i),int(j)
def paired(s,i,j):
    a,b=s[:,i],s[:,j]
    d=a.astype(float)-b.astype(float)
    plus,minus=int((d==1).sum()),int((d==-1).sum())
    return dict(arm1=ORDERS[i],arm2=ORDERS[j],n=len(a),sim1=int(a.sum()),sim2=int(b.sum()),plus=plus,minus=minus,gap=d.mean(),se=d.std(ddof=1)/np.sqrt(len(a)),
        sign_p=float(binomtest(plus,plus+minus).pvalue) if plus+minus else 1.)
def score():
    methods={0:1,1:228,2:28,'runs':132}
    assert all(len(matches(k))==v for k,v in methods.items())
    picks=[];out=[];checks=[];profiles=[]
    for style in STYLES:
        for model in TRANSMISSION:
            rec=dict(spectrum=style,rule=model)
            y,loss,stats=read(style,model)
            alive=loss<0
            assert np.array_equal(stats[:,1:,0],loss)
            assert np.all((y[:,:,0,0]>0)==(stats[:,0:1,0]<0))
            assert np.all(np.isfinite(y[:,:,:,1])==(y[:,:,:,0]>0))
            for k,num in methods.items():
                a,b=choose(matches(k),alive[:SPLIT]) if k else (0,len(ORDERS)-1)
                discovery=paired(alive[:SPLIT],a,b)
                picks.append(dict(**rec,match=['block','pairs','triples'][k] if type(k)==int else k,pairs=num,discovery=discovery['gap'],**paired(alive[SPLIT:],a,b)))
            held=alive[SPLIT:].mean(axis=0)
            checks.append(dict(**rec,pre_survivors=int((stats[:,0,0]<0).sum()),N=N,work=stats[:,:,2].sum(),updates=stats[:,:,3].sum(),held_min=held.min(),held_max=held.max(),held_range=np.ptp(held)))
            for j,v in enumerate(ORDERS):
                out.append(dict(**rec,history=v,switches=sum(p!=q for p,q in zip(v,v[1:])),discovery=int(alive[:SPLIT,j].sum()),held=int(alive[SPLIT:,j].sum()),all_survivors=int(alive[:,j].sum()),held_fraction=held[j]))
                for t,h in enumerate(T):
                    data=y[SPLIT:,j,t]
                    z=data[data[:,0]>0]
                    r=dict(**rec,history=v,step=h,n=len(data),alive=len(z),survival=len(z)/len(data),N_all=data[:,0].mean())
                    for i,ix in enumerate(IX):
                        name=COLUMNS[ix]
                        r[name]=np.mean(z[:,i]) if len(z) else ''
                        if name in ('N','x','relative_kg'):
                            for u in (10,50,90):r[name+'_p'+str(u)]=np.percentile(z[:,i],u) if len(z) else ''
                    profiles.append(r)
    dump(R/'matched.csv',picks);dump(R/'all.csv',out);dump(R/'work.csv',checks);dump(R/'profiles.csv',profiles)
    def nwin(k,cutoff,rule=TRANSMISSION):
        return sum(bool(r['gap']>cutoff) for r in picks if r['spectrum']=='ends' and r['match']==k and r['rule'] in rule)
    put(R/'decisions.json',dict(F1=nwin('block',.25,('midparent',))==1,F2=nwin('pairs',.1)>=2,F3=nwin('triples',.05)>=1,n_F2=nwin('pairs',.1),n_F3=nwin('triples',.05)))
    for r in picks[:16]:print(r['rule'],r['match'],r['arm1'],r['arm2'],round(r['discovery'],4),round(r['gap'],4))
    print(get(R/'decisions.json'))
if __name__=='__main__':
    if 'score' not in sys.argv:run()
    score()