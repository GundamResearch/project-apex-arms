"""Test facultative grasp under kinematic and demographic constraints."""
from transmission import *
from bite_law import build_code
import hand_test as ht
BPLUS=BH/'deployment'
NG2=28
GEN2=AG+['arm_use','load_response']
def switch(t,c,d):
    code=add_record(build_code(False,t,c,d,('assay.h','arena.h','ledger.h','snapshot.h','transmit.h')))
    assert code.count('C_ACTION')==1 and code.count('C_ASSORT')==1
    def sub(a,b):
        nonlocal code
        if code.count(a)!=1:raise KeyError((a,code.count(a)))
        code=code.replace(a,b)
    sub('#define NG 26\n','#define NG 28\n')
    sub('#define PWIDTH (2*NG+ITEMS+10)','#define PWIDTH (2*26+ITEMS+10)')
    sub('int area=k<2?NG:HQ;','int area=k<2?26:HQ;')
    sub('v.overhead=p[C_ARMCOST]', '''if(p[C_ACTION]<.5){
     v.neural+=p[C_ASSORT]*(.0015*sq(g[26])+.002*sq(g[27]));
 }
 v.overhead=p[C_ARMCOST]''')
    sub('R hand=pull(b,w.score)*p[C_CONTACT];','''if(w.score>0. && p[C_ACTION]<.5){
    Words voluntary=blocks(s,106+8*t);
    R nominal=9.80665*v.mass*(.061+.047*v.flight+.029*v.defense)*p[C_OPPOSE];
    R bias=.62*noise(voluntary.a)/(b.vis*(1.-h.wood)+b.olf*h.wood);
    R challenge=bound(LN(nominal/high(10.,bite.force))+bias,-2.75,2.75);
    if(uniform(voluntary.b)>=sigmoid(g[26]+g[27]*challenge)){
       w.score=0.;w.pose=-1;
    }
 }
 R hand=pull(b,w.score)*p[C_CONTACT];''')
    return code
@lru_cache(maxsize=8)
def first(t,c,d,device,vector):
    code=switch(t,c,d)
    names=KERNELS+['allele_probability','transmission']
    if device:return dict(zip(names,gpu(code,names)))
    lib=cpu(code,vector)
    out={k:getattr(lib,k) for k in names}
    for k in out:out[k].restype=None
    return out
class FreeUse(Tracer):
    def __init__(self,turns=24,cap=64,case='trunk',cells=KEYS,device=True,vector=True):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=first(turns,cap,self.d,device,vector)
        self.geo=shape_files(case,device,False);self.sync()
    def call(self,key,size,*a,**kw):
        if key=='start_life' and a[0].shape[-2]==26:return # defer until 28 slots are allocated
        if key=='transmission':
            assert size==self.w*NG
            size=self.w*NG2
        super().call(key,size,*a,**kw)
    def start(self):
        self.call('start_life',self.z*6*self.cap,self.recipe,self.pop,self.seeds,self.params,self.pool)
    def allocate(self,worlds,clock=1):
        # Community uses 26 named summary coordinates. The late decisions are recorded separately.
        super().allocate(worlds,clock)
        xp=self.xp
        b=xp.zeros((self.w,4,NG2,4))
        b[:,:,:26]=self.recipe
        self.recipe=b
        self.pool=xp.empty((self.z,6*self.cap,NG2));self.grown=xp.empty_like(self.pool)
        self.pre=xp.empty((self.z,self.cap,NG2));self.impulse=xp.empty_like(self.pre)
        self.history=xp.empty((self.steps,self.w,NG2,6))
        self.start()
        return self
    def run(self,times=None,finish=None,keep=False,visit=None):
        z=super().run(times,finish,False,visit)
        if keep:z['genes']=self.host(self.pool).reshape(self.w,self.d,6*self.cap,NG2)
        return z


def account_all(s,d):
    v=s.host(s.history[:s.index])
    t=np.concatenate([d['qc'][...,0].sum(2),d['terminal'][None,:,:,0].sum(2)])
    live=t[1:]>0
    a,b,c,e,f,g=v.transpose(3,0,1,2)
    change=np.stack([b-a,c-b,e-c,f,g-e-f,g-a],-1)
    change[~live]=0.
    assert v.shape[2]==NG2 and np.isfinite(v).all()
    assert np.all(np.diff((t>0).astype(int),axis=0)<=0)
    ids=d['time'];y=d['snapshot'].sum(2)
    census=y[:,:,3:3+NG]/np.maximum(y[:,:,0,None],1.)
    diff=abs(a[ids,:,:NG]-census).max()
    last=np.concatenate([a[:1],g])[live.sum(0),np.arange(s.w)]
    err=abs(change.sum(0)[:,:,:5].sum(2)-last+a[0]).max()
    between=abs(a[1:]-g[:-1]).max()
    if max(diff,err,between)>1.e-10:raise ArithmeticError((diff,err,between))
    edges=CUTS*s.clock
    assert edges[-1]==s.index
    dd=np.stack([change[u:v].sum(0) for u,v in zip(edges,edges[1:])],1)
    nn=np.stack([live[u:v].sum(0) for u,v in zip(edges,edges[1:])],1)
    return dict(transmission=dd,duration=nn.astype('u2'),initial=a[0],endpoint=last,decision=a[ids,:,26:].swapaxes(0,1)),dict(census=diff,sum=err,steps=between)


REPS=128
SALT=630014519
CORE=[0,272]
DIAG=CORE+[1825,254,440,601]
@lru_cache(maxsize=1)
def universe():
    return get(ht.OB/'grid/design.json')['configurations']
def cells():
    cases=[]
    for j,i in enumerate(DIAG):
        base=dict(block=j,id=i,clock=1,filter=2,transfer='selected',case='trunk',
                  agency='obligate',cost=1.,market=True,social=True,neutral=False,relax=1.,shape='default')
        for guild,stage in product(GUILD,['arms_only','all']):
            entry=base|dict(guild=guild,stage=stage)
            for decision in ['obligate','conditional']+(['coin'] if i in CORE else []):
                for use in ['on','off']:cases.append(entry|dict(agency=decision,use=use,arm='central'))
            if i not in (0,272,1825) or guild not in ('H0','HR'):continue
            tests=dict(early=dict(filter=0),strict=dict(filter=1),freejaw=dict(filter=3),
                rapid=dict(clock=2),lowmut=dict(relax=.4),constrained=dict(shape='constrained'),drift=dict(neutral=True),
                nomarket=dict(market=False),alone=dict(social=False),cheap=dict(agency='conditional',cost=0.),
                initial=dict(transfer='physical'),constants=dict(transfer='founders'),
                solitary=dict(social=False,market=False))
            for label in ['compact','limited','offset','broad','hook']:tests[label]=dict(case=label)
            for label,a in tests.items():
                if i==0 and label in ('initial','constants'):continue
                for use in ['on','off']:cases.append(entry|a|dict(arm=label,use=use))
    return cases
def define(h,n,step=0):
    cfg=universe()[h['id']]
    g=G0.copy()
    if h['transfer']!='physical':
        for k in ['mass','head','neck']:g[AG.index(k)]=cfg[k]
    p={}
    if h['transfer']!='founders':
        p.update({k:cfg[k] for k in cfg if k in PARAM})
    p.update(account=1.,early=float(h['filter']),neutral=float(h['neutral']),
         scav=float(h['market']),social=float(h['social']),action=float(h['agency']=='obligate'),assort=h['cost'])
    herb,rival=GUILD[h['guild']]
    base=SALT+100000*h['block']+step
    return [spec(seed=base+j,stage=h['stage'],prey=herb,competitor=rival,founder=tuple(g),controls=p) for j in range(n)]
def initialise(s,rows,n,step=0):
    group=[k for h in rows for k in define(h,n,step)]
    s.allocate(group,rows[0]['clock'])
    a=s.host(s.recipe)
    for j,h in enumerate(rows):
        cfg=universe()[h['id']]
        x=slice(j*n,(j+1)*n)
        if h['transfer']!='physical':
            for target,key in enumerate(('s','b')):
                a[x,target+2,:5,0]=[cfg[key+'_'+k] for k in HG]
        if not h['market']:a[x,:2,25,[0,3]]=0.
        if not h['social']:a[x,:2,24,[0,3]]=0.
        if h['shape']=='constrained':
            a[x,0,3:7,2]=np.log([1.35,1.60,1.25,1.25])
        a[x,0,3:7,3]*=h['relax']
        if h['agency']=='conditional':
            a[x,0,26:]=[[0,-4.,4.,.16],[0,-3.,3.,.14]]
            if h['guild'] in ('HR','H0R'):a[x,1,26:]=a[x,0,26:]
        if h['use']=='off':s.params[s.w+j*n:s.w+(j+1)*n,PARAM.index('contact')]=0.
    assert np.all((a[:,:,:,0]>=a[:,:,:,1])&(a[:,:,:,0]<=a[:,:,:,2]))
    s.recipe=s.xp.asarray(a)
    s.start()
    return group
def extract(s,rows,n):
    start=perf_counter()
    group=initialise(s,rows,n)
    qq=s.clock
    pts=[(k+1)*qq-1 if k else 0 for k in TICKS_BK]
    result=s.run(pts,keep=True,visit=(endpoint:=Endpoints(s)))
    gpu_s=perf_counter()-start
    record,q=account_all(s,result)
    out=trim(s,result,[FIELDS[k] for k in TRAJECTORY],())|record|dict(derived=endpoint.out)
    checks=result['qc']
    assert np.array_equal(record['duration'].sum(1)==s.steps,result['terminal'][:,:,0].sum(1)>0)
    hd=dict(start_keys=[k.seed for k in group[::n]],rep=n,n=len(group),turns=s.turns,capacity=s.cap,steps=s.steps,
             max_err=checks[...,7:12].max((0,1,2)).tolist(),breeders=checks[...,:4].sum((0,1,2)).tolist(),
             path_check=q,gpu_s=gpu_s,elapsed=perf_counter()-start)
    return out,hd


def run():
    BPLUS.mkdir(exist_ok=True,parents=True)
    t=cells();b=defaultdict(list)
    for i,h in enumerate(t):b[h['case'],h['clock']].append(i)
    plan=dict(rep=REPS,ticks=TICKS_BK,cells=[dict(cell=i,label=h,example=asdict(define(h,1)[0])) for i,h in enumerate(t)],
           history=TRAJECTORY,columns=ALL,regions=KEYS,derived=Endpoints.names,cuts=CUTS.tolist(),effects=TXNAMES,
           fate=FATES,bounds=EDGES,coordinates=GEN2,source=sha(ht.OB/'grid/design.json'))
    file=BPLUS/'plan.json'
    if file.exists():assert get(file)==json.loads(json.dumps(plan))
    else:put(file,plan)
    sig=sha(file)
    tc=perf_counter();count=ix=0
    with Meter(.80) as log,ThreadPoolExecutor(1) as pool:
        work=None
        for (case,clock),group in b.items():
            s=None
            for r in range(0,len(group),3):
                part=group[r:r+3]
                count+=len(part)
                f=BPLUS/f'p{ix:04d}.npz';ix+=1
                m=f.with_suffix('.json')
                if f.exists() and m.exists():
                    a=get(m);assert a['sha']==sha(f) and a['design']==sig and a['cells']==part
                    continue
                log.active=f.stem
                if s is None:s=FreeUse(case=case)
                y,a=extract(s,[t[k] for k in part],REPS)
                a.update(cells=part,design=sig,case=case)
                if work:work.result()
                work=pool.submit(checkpointer,f,a,y)
                if ix%4==1 or count==len(t):
                    print(count,len(t),case,clock,round(a['elapsed'],2),round(perf_counter()-tc,1),flush=True)
                    if log.records:dump(BPLUS/('profile_'+log.stamp.replace(':','-')+'.csv'),log.records)
            del s
        if work:work.result()
    put(BPLUS/('device_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
if __name__=='__main__':run()
