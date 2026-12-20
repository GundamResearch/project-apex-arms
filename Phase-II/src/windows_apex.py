"""BQ3 | Switch expression during population establishment and after it.
Population time is external to the animals. No signal reveals future exposure.
"""
from bounded import rewrite
from branches import *
import json
WINDOWS=BH/'windows'
AXIS=[19,20,24]
VAULT=957160777
FOCUS_POLICIES=['whole','never','first32','last32','first80','last80','after32','before32','after80','before80','off','shuffle','innate','half','informed']
NPRIMARY=2048
NEXTRA=512
TICKS=[0,1,3,7,15,31,32,63,79,80,131,175,183,184,231,232,263]
def period(k):
    a,b=dict(first32=(0,32),last32=(232,264),first80=(0,80),last80=(184,264),after32=(32,264),
             before32=(0,232),after80=(80,264),before80=(0,184),never=(0,0)).get(k,(0,264))
    return a,b
@lru_cache(maxsize=4)
def exprcode(t,c,d,device,vector):
    txt=rewrite(program(('assay.h','arena.h','ledger.h','snapshot.h'),False,t,c,d))
    def sub(a,b):
        nonlocal txt
        if txt.count(a)!=1:raise ValueError((a,txt.count(a)))
        txt=txt.replace(a,b)
    # Two copies of the configuration, effect of the second restricted to the focal species.
    sub('const R *p=pars+NP*w;','const R *p=pars+NP*(w+(k==0?patches/DEM:0));')
    assert txt.count('C_ASSORT')==1
    # Binary reinforcement encodes a kill only. Arrest feedback encodes interception.
    # Perfect route observation as a benchmark. A route is then forced to be locally matched.
    sub('if(p[C_FAKE]>r(.5)){','''if(p[C_ASSORT]>.5 && p[C_ASSORT]<1.5)m.value=w.stage==4?.84:-.40;
    if(p[C_ASSORT]>1.5 && p[C_ASSORT]<2.5)m.value=w.stage>=3?.84:-.40;
    if(p[C_FAKE]>.5){''')
    sub('w.route=route;w.learned=', 'if(p[C_ASSORT]>2.5)route=best;w.route=route;w.learned=')
    # Switching is its own involution, applied outside every observational census.
    txt+='''
ENTRY void toggle(R *pool,R *carrier,int n){
 LOOP(n){
    int i0=i/CAP,j=i%CAP;
    R *g=pool+((long long)i0*SPACE+j)*NG;
    R *sink=carrier+(long long)i*3;
    for(int a=0;a<3;++a){
        int b=a==2?24:19+a;
        R x=g[b];g[b]=sink[a];sink[a]=x;
    }
 }
}
'''
    names=KERNELS+['toggle']
    if device:return dict(zip(names,gpu(txt,names)))
    lib=cpu(txt,vector);result={k:getattr(lib,k) for k in names}
    for f in result.values():f.restype=None
    return result
class Expression(Simulator):
    def __init__(self,turns=24,cap=64,case='trunk',cells=KEYS,device=True,vector=True):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=exprcode(turns,cap,self.d,device,vector)
        self.geo=shape_files(case,device,False);self.sync()
        self.span=(0,264)
    def allocate(self,worlds,clock=1):
        super().allocate(worlds,clock)
        xp=self.xp
        self.params=xp.concatenate([self.params,self.params])
        self.carrier=xp.zeros((self.z,self.cap,3),dtype='f8')
        return self
    def feed(self,log=None):
        lo,hi=self.span
        if lo<=self.index<hi:return super().feed(log)
        self.call('toggle',self.z*self.cap,self.pool,self.carrier)
        super().feed(log)
        self.call('toggle',self.z*self.cap,self.pool,self.carrier)
def primary():
    return [dict(label='standard',arm=k,block=0) for k in FOCUS_POLICIES]
EXPERIMENTS={
    'cycle':dict(sequence='cycle'),
    'backward':dict(sequence='backward'),
    'flat':dict(sequence='flat'),
    'spread':dict(start='west'),
    'north':dict(start='north'),
    'few':dict(ninit=6),
    'packed':dict(ninit=64),
    'heavier':dict(mass=1.38),
    'lighter':dict(mass=.58),
    'prey0':dict(guild='H0R'),
    'solo':dict(guild='H'),
    'static_rival':dict(guild='HR0'),
    'wind':dict(regime='wind'),
    'flip':dict(regime='flip'),
    'ordinary':dict(regime='ordinary'),
    'kill':dict(feedback=1.),
    'interception':dict(feedback=2.),
    'nosocial':dict(social=0.),
    'half_bill':dict(mindcost=.5),
    'no_bias':dict(early=1.),
    'abundant':dict(food='usual'),
    'resident':dict(sequence='cycle',warm='keep'),
    'resident_reset':dict(sequence='cycle',warm='reset'),
    'resident_numbers':dict(sequence='cycle',warm='census'),
    'resident_early':dict(sequence='flat',warm='keep'),
    'resident_reseed':dict(sequence='cycle',warm='reseed'),
    'no_travel':dict(disp=0.),
    'diverse':dict(mut=1.6,spread=1.6),
    'weaker':dict(resource=.47),
    'hard':dict(fecund=.785)
}
def extra():
    for b,(name,d) in enumerate(EXPERIMENTS.items(),1):
        for k in ('whole','never','first32','last32','off','shuffle','first80','after32'):
            yield dict(label=name,arm=k,block=1)|d
def worlds(x,offset,n,pre=False):
    g=G0.copy();g[0]=np.log(x.get('mass',1.))
    herb,comp=GUILD[x.get('guild','HR')]
    p=FOOD[x.get('food','thin')]|INFO[x.get('regime','stable')]|dict(account=1.)
    use={'regime','food','label','arm','block','guild','start','ninit','mass','sequence','feedback','warm','social','mindcost'}
    for k,v in x.items():
        if k not in use:p[k]=v
    seed=VAULT+1000000*x['block']+100000*int(pre)+offset
    variant='innate' if x['arm']=='innate' else 'default'
    return [spec(seed=seed+i,prey=herb,competitor=comp,founder=tuple(g),variant=variant,controls=p,
            start='empty' if pre else x.get('start','plains')) for i in range(n)]
def init(s,x,offset,n,pre=False):
    w=worlds(x,offset,n,pre)
    configured(s,w);xp=s.xp;k=x['arm']
    s.span=period(k)
    if 'ninit' in x and not pre:
        s.pop[:,0,0]=x['ninit']
        s.call('start_life',s.z*6*s.cap,s.recipe,s.pop,s.seeds,s.params,s.pool)
    focal=dict(social=x.get('social',1.),mindcost=x.get('mindcost',1.),assort=x.get('feedback',0.))
    focal.update(dict(off=dict(learning=0.),shuffle=dict(fake=1.),half=dict(mindcost=.5),informed=dict(assort=3.)).get(k,{}))
    for k,v in focal.items():s.params[s.w:,PARAM.index(k)]=v
    r=x.get('sequence','ordered')
    seq=np.arange(264)
    if r=='flat':seq[:]=0
    if not pre:
        if r=='cycle':seq=np.roll(seq,-132)
        if r=='backward':seq=seq[::-1].copy()
    if r!='ordered':
        q=xp.asarray(seq)
        s.env=xp.ascontiguousarray(s.env[q]);s.road=xp.ascontiguousarray(s.road[q])
    return w[0].seed
def count_all(res):
    h=res['qc'][...,:4].astype('u2')
    end=res['terminal'][None].astype('u2')
    return np.concatenate([h,end],axis=0).sum(2,dtype='u2').transpose(1,0,2)
def warmup(s,x,offset,n):
    if 'warm' not in x:return {},{}
    style=x['warm']
    seed=init(s,x,offset,n,True)
    res=s.run([0,131],finish=132)
    pre=dict(pre_census=count_all(res),pre_adult=res['snapshot'][-1].sum(1).astype('f4'))
    assert pre['pre_census'][:,:,0].sum()==0
    counts=s.pop[:,:,1:].copy()
    # Save just the three non-focal guilds. Parents without a newborn census stay gone.
    state=s.pool[:,s.cap:].copy()
    h=res['qc']
    meta=dict(pre_seed=seed,pre_steps=132,pre_breeders=h[...,:4].sum((0,1,2)).tolist(),pre_err=h[...,7:12].max((0,1,2)).tolist())
    return (style,counts,state),(pre,meta)
def initialize(s,x,offset,n):
    restart,history=warmup(s,x,offset,n)
    seed=init(s,x,offset,n)
    if not restart:return seed,{},{}
    style,counts,state=restart
    # reset = restart every guild. census = keep counts but reset resident genomes.
    # reseed = keep evolved genomes at original counts by cycling through existing seeds.
    # Never resurrect locally absent residents in the reseed control.
    if style=='keep':
        s.pop[:,:,1:]=counts;s.pool[:,s.cap:]=state
    elif style=='census':
        s.pop[:,:,1:]=counts
        s.call('start_life',s.z*6*s.cap,s.recipe,s.pop,s.seeds,s.params,s.pool)
    elif style=='reseed':
        xp=s.xp
        starts=[0,s.cap,3*s.cap]
        for j,m in enumerate((s.cap,2*s.cap,2*s.cap)):
            k=starts[j]
            target=xp.where(counts[:,:,j]>0,s.pop[:,:,j+1],0)
            s.pop[:,:,j+1]=target
            v=xp.arange(m,dtype='u4')[None,:]
            at=v%xp.maximum(1,counts[:,:,j].reshape(-1,1))
            source=state[xp.arange(s.z)[:,None],k+at]
            s.pool[:,s.cap+k:s.cap+k+m]=xp.where((v<target.reshape(-1,1))[...,None],source,0.)
    else:assert style=='reset'
    return seed,*history
def sample(s,x,offset,n):
    t=perf_counter()
    seed,out,meta=initialize(s,x,offset,n)
    v=s.run(TICKS,keep=True)
    elapsed=perf_counter()-t
    assert (s.host(s.carrier)==0.).all()
    data=trim(s,v,[FIELDS[k] for k in TRAJECTORY])
    census=count_all(v)
    assert (census[:,0,0]>0).all()
    out.update(data,census=census)
    h=v['qc']
    meta.update(n=n,offset=offset,seed=seed,steps=264,max_err=h[...,7:12].max((0,1,2)).tolist(),
        breeders=h[...,:4].sum((0,1,2)).tolist(),gpu_s=elapsed,elapsed=perf_counter()-t)
    return out,meta
def groups(group):
    if group=='main':return primary(),NPRIMARY
    if group=='extra':return list(extra()),NEXTRA
    raise ValueError(group)
def run(group,width=512):
    folder=WINDOWS/group;folder.mkdir(exist_ok=True,parents=True)
    design,n=groups(group)
    plan=dict(rows=design,keys=n,width=width,ticks=TICKS,history=TRAJECTORY,columns=ALL,regions=KEYS,cut=132,
              states=['pre_census','pre_adult'],fates=FATES,bounds=EDGES,first=VAULT)
    book=folder/'plan.json'
    if book.exists():assert get(book)==json.loads(json.dumps(plan))
    else:put(book,plan)
    pin=sha(book)
    t=perf_counter();total=len(design)*n
    s=None;done=0
    with Meter(.8) as meter,ThreadPoolExecutor(1) as pool:
        work=None
        for j,x in enumerate(design):
            for a in range(0,n,width):
                size=min(width,n-a)
                f=folder/f'p{j:03d}_{a:04d}.npz';m=f.with_suffix('.json');done+=size
                if f.exists() and m.exists():
                    z=get(m);assert z['sha']==sha(f) and z['design']==pin and z['offset']==a and z['cell']==j
                    continue
                meter.active=f.stem
                if s is None:s=Expression()
                out,h=sample(s,x,a,size)
                h.update(cell=j,design=pin,turns=s.turns,capacity=s.cap)
                if work:work.result()
                work=pool.submit(checkpointer,f,h,out)
                if done%(4*width)==width or done==total:
                    print(group,done,total,j,x['label'],x['arm'],round(h['gpu_s'],2),round(perf_counter()-t,1),flush=True)
                    if meter.records:dump(folder/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
        if work:work.result()
        if meter.records:dump(folder/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
    put(folder/('run_'+meter.stamp.replace(':','-')+'.json'),dict(stats=meter.stats(),model=model(),steps=s.steps if s else 264,end=utc()))
if __name__=='__main__':run('main');run('extra')
