"""BQ8 + BQ9. Individual-trait swaps and alternative herbivore economies."""
from resident import *
from home_panel import expected_first
from moments import decimal
HERE=BH/'herbivory'
DIETS={f'b{round(b*1000):03d}_h{h}':dict(bridge=b,thermal_size=h) for b in [0.,.075,.15,.30] for h in [1,0]}
DIETS.update(no_cost=dict(locomote=0.),double_cost=dict(locomote=2.),free_flat=dict(locomote=0.,thermal_size=0.),
             weak=dict(oppose=.5),heavy=dict(oppose=2.),unbiased=dict(early=2.),small=dict(ceiling=1.))
def plan(g):
    if g=='split':
        names=['reference'];n=1024;width=256;block=71
    elif g=='guild':
        names=['reference'];n=768;width=384;block=72
    elif g=='diet':
        names=list(DIETS);n=384;width=384;block=73
    else:raise KeyError(g)
    features=(['small_mass','small_rest','large_mass','large_rest'] if g=='guild' else HG)+['rival']
    codes=list(range(1<<len(features))) if g!='diet' else [0,1,30,31,32,63]
    return dict(group=g,features=features,width=width,block=block,n=n,conditions=names,codes=codes,
        columns=ALL,ticks=OBSERVE,traits=AG,sites=KEYS,diets=DIETS,history=RECENT,mapping={'bridge':'slope','thermal_size':'height','locomote':'cost'})
def substitution(c,g):
    # Relative coordinates in the buffer for residents. The rival takes the first c slots.
    if g=='guild':
        sl=[]
        for a in [slice(c,3*c),slice(3*c,5*c)]:sl.extend([(a,slice(1)),(a,slice(1,5))])
    else:sl=[(slice(c,None),slice(i,i+1)) for i in range(5)]
    return sl+[(slice(c),slice(None))]
def config(g,condition):
    controls={'bridge':0.,'thermal_size':1.,'locomote':1.}|DIETS.get(condition,{})
    controls.pop('ceiling',None)
    return controls|dict(label=condition,arm='whole',sequence='cycle',block=plan(g)['block'])
def code(t,c,d):
    src=rewrite(program(('assay.h','arena.h','ledger.h','snapshot.h'),False,t,c,d))
    for k in ['BRIDGE','LOCOMOTE','THERMAL_SIZE']:assert src.count('C_'+k)==1
    def transform(a,b):
        nonlocal src
        a=decimal(a)
        if src.count(a)!=1:raise KeyError((a,src.count(a)))
        src=src.replace(a,b)
    transform('R tall=EX(.145*x.logm);','''R tall=EX(.145*p[C_THERMAL_SIZE]*x.logm);
    if(p[C_LOCOMOTE]!=1.){
        R cost=p[C_LOCOMOTE];
        x.need=nutrition*(1.+cost*(.23*sq(x.defense)+.17*sq(x.vigil)+.24*sq(x.flight)));
        access=(1.-cost*.18*x.vigil)*(1.-cost*.08*x.defense);
    }''')
    transform('f[7]=diet;f[8]=rate;', '''if(p[C_BRIDGE]!=0.)rate*=EX(-p[C_BRIDGE]*LN(f[0]/(s?4500.:850.)));
         f[7]=diet;f[8]=rate;''')
    return src
@lru_cache(maxsize=2)
def browse_kernels(device):
    body=code(24,64,8)
    if device:return dict(zip(KERNELS,gpu(body,KERNELS)))
    lib=cpu(body,True)
    out={k:getattr(lib,k) for k in KERNELS}
    for k in out.values():k.restype=None
    return out
class Browser(Simulator):
    def __init__(self,device=True):
        self.cells=tuple(KEYS);self.turns=24;self.cap=64;self.case='trunk';self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=browse_kernels(device);self.geo=shape_files(self.case,device,False);self.sync()
def setup(s,g,name,off,n,prior):
    x=config(g,name)
    w=worlds(x,off,n,prior)
    if name=='small':w=[replace(v,variant='pwall') for v in w]
    configured(s,w)
    if not prior:
        for key in ('env','road'):
            z=getattr(s,key)
            setattr(s,key,s.xp.ascontiguousarray(s.xp.roll(z,-132,axis=0)))
    return w[0].seed
def mature(s,g,name,off,n):
    t=perf_counter()
    seed=setup(s,g,name,off,n,True)
    sol=s.run([0,31,63,99,131],finish=132)
    assert sol['terminal'][:,:,0].sum()==0
    q=sol['qc']
    counts=s.host(s.pop)
    wall=[];parts=[];xp=s.xp
    for j in range(2):
        z=s.pool[:,s.cap*(2+2*j):s.cap*(4+2*j),:5].reshape(n,s.d,-1,5)
        ok=xp.arange(2*s.cap)<s.pop[:,:,j+2,None]
        b=s.recipe[:,j+2,0]
        w=xp.stack([ok&(z[:,:,:,0]>=b[:,2,None,None]-b[:,3,None,None]),ok&(z[:,:,:,0]<=b[:,1,None,None]+b[:,3,None,None])],axis=3)
        wall.append(s.host(w.sum((1,2))))
        parts.append(s.host(xp.where(ok[...,None],z,0.).sum((1,2))))
    out=dict(pop=counts.astype('u2'),census=count_all(sol),past=sol['snapshot'].sum(2),
             walls=np.stack(wall,1).astype('u2'),parts=np.stack(parts,1))
    meta=dict(label=name,offset=off,seed=seed,n=n,epochs=132,elapsed=perf_counter()-t,site=digest(counts[:,:,1:]),
         err=q[...,7:12].max((0,1,2)).tolist(),breeders=q[...,:4].sum((0,1,2)).tolist())
    return (s.pop.copy(),s.pool[:,s.cap:].copy(),meta['site']),out,meta
def restore(s,g,name,u,pre,off,n):
    key=setup(s,g,name,off,n,False)
    c=s.cap
    s.pop[:,:,1:]=pre[0][:,:,1:]
    s.call('start_life',s.z*6*c,s.recipe,s.pop,s.seeds,s.params,s.pool)
    target=s.pool[:,c:]
    for j,(a,b) in enumerate(substitution(c,g)):
        if u&(1<<j):target[:,a,b]=pre[1][:,a,b]
    return key
def simulate(s,g,name,u,pre,off,n):
    t=perf_counter()
    key=restore(s,g,name,u,pre,off,n)
    initial=digest(s.host(s.pool[::s.d,:40]))
    assert digest(s.host(s.pop)[:,:,1:])==pre[2]
    expected=[]
    def save(z):
        if z.index==0:expected.append(expected_first(z))
    r=s.run(OBSERVE,visit=save)
    q=r['qc'];y=r['snapshot'].sum(2)
    out=dict(census=count_all(r),first=y[0],last=y[-1],
        path=y[:,:,[FIELDS[k] for k in RECENT]].transpose(1,0,2).astype('f4'),offspring=expected[0])
    assert (out['census'][:,0,0]==40).all()
    meta=dict(label=name,mask=u,seed=key,n=n,offset=off,site=pre[2],founder=initial,epochs=264,
        elapsed=perf_counter()-t,err=q[...,7:12].max((0,1,2)).tolist(),breeders=q[...,:4].sum((0,1,2)).tolist())
    return out,meta
def execute(g):
    path=HERE/g;path.mkdir(parents=True,exist_ok=True)
    p=plan(g);f=path/'plan.json'
    if f.exists():assert get(f)==json.loads(json.dumps(p))
    else:put(f,p)
    sig=sha(f)
    size=p['width']
    total=p['n']*len(p['conditions'])*len(p['codes'])
    s=None;k=0;t=perf_counter()
    with Meter(.8) as log,ThreadPoolExecutor(1) as pool:
        job=None
        for name,i in product(p['conditions'],range(0,p['n'],size)):
            pre=None
            for mask in p['codes']:
                k+=size
                file=path/f'{name}_{i:04d}_{mask:02d}.npz';m=file.with_suffix('.json')
                if file.is_file() and m.is_file():
                    old=get(m);assert old['design']==sig and old['sha']==sha(file)
                    continue
                if s is None:s=Browser()
                if pre is None:
                    log.active='prior'
                    pre,o,a=mature(s,g,name,i,size);a.update(design=sig)
                    checkpointer(path/f'prior_{name}_{i:04d}.npz',a,o)
                log.active=file.stem
                v,b=simulate(s,g,name,mask,pre,i,size);b.update(design=sig)
                if job:job.result()
                job=pool.submit(checkpointer,file,b,v)
                if k%(size*4)==size or k==total:
                    print(g,k,total,name,i,mask,round(b['elapsed'],3),round(perf_counter()-t,1),flush=True)
                    if log.records:dump(path/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
            del pre
        if job:job.result()
        if log.records:dump(path/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(path/('device_'+log.stamp.replace(':','-')+'.json'),dict(stats=log.stats(),model=model()))
if __name__=='__main__':
    for group in ['split','guild','diet']:execute(group)
