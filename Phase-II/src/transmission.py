"""BN. Trace every inherited coordinate without changing the primary transition.
Instrumentation is assembled from exactly the same original text as BK.
"""
from branches import *
from assay import *
from community import prepare
BN=BH/'inheritance'
TXNAMES=['geographic','selection','segregation','mutation','reflection','total']
CUTS=np.array([0,16,80,176,264])
def add_record(code):
    def sub(a,b):
        nonlocal code
        if code.count(a)!=1:raise RuntimeError((a,code.count(a)))
        code=code.replace(a,b)
    # Supplemental policy applies only to the focal hunts. The ledger itself is unchanged.
    sub('const R *p=pars+NP*w;','const R *p=pars+NP*(w+(k==0?patches/DEM:0));')
    sub('U *moved,int gen,int groups','U *moved,U *origins,R *pre,R *jump,int gen,int groups')
    sub('if(src!=d)ADDU(flow);','if(src!=d)ADDU(flow); if(k==0)ADDU(origins[w*DEM+src]);')
    point='R x=((choose>>a0)&1u)?mate0[a0]:mate1[a0];'
    sub(point,point+'''
                if(k==0){
                    long long address=((long long)loc*CAP+ii)*NG+a0;
                    pre[address]=x;
                    jump[address]=p[C_MUT]*v[3]*words_at(b,r0);
                }''')
    return code
@lru_cache(maxsize=12)
def traced(steps,c,d,device,vector):
    code=add_record(program(('assay.h','arena.h','ledger.h','snapshot.h','transmit.h'),False,steps,c,d))
    keys=KERNELS+['allele_probability','transmission']
    if device:return dict(zip(keys,gpu(code,keys)))
    lib=cpu(code,vector)
    result={k:getattr(lib,k) for k in keys}
    for f in result.values():f.restype=None
    return result
class Tracer(Simulator):
    def __init__(self,turns=24,cap=64,case='trunk',cells=KEYS,device=True,single=False,vector=True):
        assert not single
        # Keep reference geometry in memory but load the optional recording kernels as one module.
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=traced(turns,cap,self.d,device,vector)
        self.geo=shape_files(case,device,False);self.sync()
    def allocate(self,worlds,clock=1):
        super().allocate(worlds,clock)
        xp=self.xp
        self.params=xp.concatenate([self.params,self.params])
        self.countsrc=xp.empty(self.z,dtype='u4')
        self.chance=xp.empty((self.z,self.cap),self.dt)
        self.pre=xp.empty((self.z,self.cap,NG),self.dt)
        self.impulse=xp.empty_like(self.pre)
        self.history=xp.empty((self.steps,self.w,NG,6),self.dt)
        return self
    def treatment(self,sel):
        """Apply only controller/physical variables that do not need ledger changes."""
        for k,v in sel.items():
            if k not in ('learning','social','fake','mindcost','contact','armcost','armrisk','gap','oppose','neuraldelay','pressure','stiffness','contactcost'):raise KeyError(k)
            self.params[self.w:,PARAM.index(k)]=v
    def evolve(self):
        z,c,gen=self.z,self.cap,self.index
        self.countsrc.fill(0)
        self.call('recruit',4*z,self.pool,self.pop,self.params,self.seeds,self.recipe,
            self.road[gen//self.clock],self.cdf,self.fert,self.grown,self.babies,self.moves,
            self.countsrc,self.pre,self.impulse,gen,cooperative=2*c)
        self.call('allele_probability',z*c,self.pop,self.cdf,self.fert,self.params,self.chance)
        self.call('transmission',self.w*NG,self.pool,self.pop,self.grown,self.babies,self.countsrc,
            self.chance,self.pre,self.impulse,self.history[gen])
        self.pool,self.grown=self.grown,self.pool
        self.pop,self.babies=self.babies,self.pop
        self.arrived,self.moves=self.moves,self.arrived
        self.index+=1
def summarize(s,d,cuts=CUTS):
    levels=s.host(s.history[:s.index])
    t=np.concatenate([d['qc'][...,0].sum(2),d['terminal'][None,:,:,0].sum(2)])
    live=t[1:]>0
    assert np.isfinite(levels).all() and np.isfinite(t).all()
    prev,source,mean,actual,raw,final=levels.transpose(3,0,1,2)
    # Sum separate finite differences in full precision for each interval.
    change=np.stack([source-prev,mean-source,actual-mean,raw,final-actual-raw,final-prev],axis=-1)
    change[~live]=0.
    assert not np.any((t[1:]>0)&(t[:-1]==0))
    # Check the field closure against an actual independently accumulated census mean.
    ids=d['time'];q=d['snapshot'].sum(2)
    nd=np.maximum(q[:,:,0,None],1)
    observation=q[:,:,3:3+NG]/nd
    observed_error=abs(prev[ids]-observation).max()
    consistency=abs(prev[1:]-final[:-1]).max() if len(prev)>1 else 0.
    ends=t[1:].astype(bool).sum(0)
    last=np.concatenate([prev[:1],final],axis=0)[ends,np.arange(s.w)]
    total=change.sum(0)
    residue=abs(total[:,:,:5].sum(2)-last+prev[0]).max()
    if max(observed_error,consistency,residue)>1.e-10:raise FloatingPointError((observed_error,consistency,residue))
    assert cuts[-1]==s.index and cuts[0]==0
    x=np.stack([change[a:b].sum(0) for a,b in zip(cuts,cuts[1:])],axis=1)
    n=np.stack([live[a:b].sum(0) for a,b in zip(cuts,cuts[1:])],axis=1).astype('u2')
    assert n.sum(1).sum()==int(live.sum())
    return dict(transmission=x,duration=n,initial=prev[0],endpoint=last),dict(census=float(observed_error),steps=float(consistency),sum=float(residue))
def rules():
    changes=dict(correct={},off=dict(learning=0.),shuffle=dict(fake=1.),alone=dict(social=0.),
       free=dict(mindcost=0.),drift={},unused=dict(contact=0.),innate={},blind=dict(social=0.,fake=1.))
    return changes
def build(s,h,rep,offset=0):
    j=h['block'];k=h['herb']
    variant=[]
    if not h['market']:variant.append('noscan')
    if k=='other':variant.append('preylock')
    if h['policy']=='innate':variant.append('innate')
    policy=FOOD[h['food']]|INFO[h['regime']]|dict(account=1.,scav=float(h['market']),neutral=float(h.get('neutral',False)))
    seed=275020316+20000*j+offset
    group=[spec(seed=seed+i,prey=k!='fixed',controls=policy,variant='+'.join(variant or ['default'])) for i in range(rep)]
    configured(s,group)
    if k=='size':
        # Other herbivore traits remain at their founder values.
        s.recipe[:,2:,1:,3]=0.
        s.call('start_life',s.z*6*s.cap,s.recipe,s.pop,s.seeds,s.params,s.pool)
    if isinstance(s,Tracer):s.treatment(rules()[h['policy']])
    return group
def layout():
    out=[]
    for i,(f,r) in enumerate(product(FOOD,INFO)):
        for h,m in product(('fixed','size','other','full'),(True,False)):
            pol=[k for k in rules() if k!='drift'] if h in ('fixed','full') and r in ('stable','wind','flip') and m else ['correct']
            for t in pol:
                out.append(dict(block=i,food=f,regime=r,herb=h,market=m,policy=t,neutral=False))
            if h=='full' and m:
                out.append(dict(block=i,food=f,regime=r,herb=h,market=m,policy='drift',neutral=True))
    return out
def display():
    return [0,15,79,175,263]
def identity():
    for gpu0 in (False,True):
        a=Simulator(cap=32,device=gpu0)
        b=Tracer(cap=32,device=gpu0)
        h=layout()[7]
        h['policy']='correct'
        for market in [True,False]:
            h['market']=market
            build(a,h,6,9000);build(b,h,6,9000)
            x=a.run([0,7,15],16,True)
            y=b.run([0,7,15],16,True)
            for label in x:np.testing.assert_array_equal(x[label],y[label])
            raw,q=summarize(b,y,[0,8,16])
            print(gpu0,market,len(layout()),q)
if __name__=='__main__':identity()
