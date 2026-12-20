"""BU. Full phenotypic evolution plus unexpressed markers over the realized pedigree."""
from transmission import *
from family_theory import LOCI,TRAITS,BASE,BUDIR,conditional
from founder_panel import distribution,digest
from functools import lru_cache
import json
DROPS=25
FIXED=16
BSTART=1132681102
BUC=['active','passive','uniform']
# all 6×6, 6×40 and 8×5 allocators use rotating original seat indices.
PATTERNS={'plains':(1,40),'one':(1,36),'two':(2,36),'six':(6,36),'small':(1,6),'eight':(8,40),'many':(6,240)}
GATE=('native','isolated')
DROP_COL=TRAITS+['phi_'+x for x in TRAITS]+['L','A','G','strong','mind','near','short','length_sq','equal_region','equal_mind','region_strong','region_near','regional_length_variance']
assert len(DROP_COL)==29
DEPTH=263
def code_bu(cap):
    assert cap==64
    c=add_record(program(('assay.h','arena.h','ledger.h','snapshot.h','transmit.h'),False,24,cap,8))
    def change(a,b):
        nonlocal c
        assert c.count(a)==1,(a,c.count(a))
        c=c.replace(a,b)
    change('ENTRY void recruit(', (ROOT/'src/drop_edges.h').read_text()+'\nENTRY void recruit(')
    change('U *origins,R *pre,R *jump,int gen','U *origins,R *pre,R *jump,U *archive,int gen')
    tag='U choose=uniform(blocks(s,7003).a)<p[C_LINKAGE]?0u:a.d;'
    change(tag,tag+'''
           if(k==0)archive[loc*CAP+ii]=encode_bu(src*CAP+j0,src*CAP+j1,choose);
''')
    # No controls other than endogenous allele expression use ASSORT in this simulator.
    assert c.count('C_ASSORT')==1
    change('} Agent;',' R fixed[NG];\n} Agent;')
    change('u->b=getbody(u->gene);','''if(slot<CAP&&p[C_ASSORT]>.5){
       for(int j=0;j<NG;++j)u->fixed[j]=u->gene[j];
       for(int j=3;j<=6;++j)u->fixed[j]=0.;
       u->fixed[19]=.24;u->fixed[20]=.5;u->fixed[21]=0.;u->fixed[24]=.16;
       u->gene=u->fixed;
   }
   u->b=getbody(u->gene);''')
    return c
@lru_cache(maxsize=2)
def assemble(dev):
    c=code_bu(64)
    keys=KERNELS+['allele_probability','transmission','markers','trees_bu','compare_bu','report_bu']
    if dev:return dict(zip(keys,gpu(c,keys)))
    q=cpu(c);r={k:getattr(q,k) for k in keys}
    for v in r.values():v.restype=None
    return r
class Descent(Tracer):
    def __init__(self,device=True):
        self.cells=tuple(KEYS);self.turns=24;self.cap=64;self.case='trunk';self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=assemble(device)
        self.geo=shape_files(self.case,device,False);self.sync()
    def allocate(self,worlds,clock=1):
        super().allocate(worlds,clock)
        self.parents=self.xp.zeros((self.steps,self.w,self.d*self.cap),'u4')
        return self
    def call(self,key,size,*a,**options):
        if key=='recruit':a=(*a[:-1],self.parents[self.index],a[-1])
        return super().call(key,size,*a,**options)
    def drops(self,saved,depth):
        t=perf_counter();xp=self.xp;m=self.z*self.cap
        high=xp.empty((m,8,DROPS),dtype='f8')
        low=xp.empty_like(high)
        for j in range(-1,depth):
            self.call('markers',m*DROPS,self.parents[max(0,j)],self.homes,self.seeds,self.params,self.recipe,
                     low,high,j)
            low,high=high,low
        live=self.parents[depth-1]
        err=xp.empty((m,8),dtype='f8')
        self.call('compare_bu',m*8,low,saved,live,err)
        largest=abs(self.host(err)).max(0)
        if largest.max()>1.e-12:raise AssertionError(('transmission',largest))
        y=xp.zeros((self.w,DROPS,len(DROP_COL)),dtype='f8')
        self.call('report_bu',self.w*DROPS,low,live,self.recipe,y)
        info=self.host(y)
        assert np.isfinite(info).all()
        tb=perf_counter()
        count=xp.zeros((self.w,8,depth+1,2),'u4')
        self.call('trees_bu',self.w*8,self.parents,live,count,depth,m,cooperative=128)
        q=self.host(count).transpose(0,2,1,3).copy()
        tc=perf_counter()
        assert (q[:,1:,:,0]<=q[:,:-1,:,0]).all() and (q[:,1:,:,1]>=q[:,:-1,:,1]).all()
        assert np.array_equal(q[:,-1,:,0],q[:,-1,:,1])
        return info,q,dict(drop_s=tb-t,tree_s=tc-tb,errors=largest.tolist())
def info_bu(k,n=192):
    for j,(f,i) in enumerate(product(FOOD,['ordinary','stable'])):
        for origin,force,law in product(PATTERNS,GATE,BUC):
            label=dict(block=j,food=f,regime=i,origin=origin,geo=force,rule=law)
            if k is None or k==j:yield label
def allocation(row,start,n):
    tag=row['origin']
    k,count=PATTERNS[tag]
    order=distribution(n,start)[:,:k]
    if tag=='plains':order[:,0]=0
    if k==8:order=np.c_[order,np.tile([6,7],(n,1))]
    return order,count
def initialize_bu(s,row,n,start=0,frozen=False):
    order,size=allocation(row,start,n)
    base=BSTART+int(row['block'])*100000+start
    params=dict(account=1.,neutral=float(row['rule']=='uniform'))|INFO[row['regime']]|FOOD[row['food']]
    history=[spec(seed=base+j,start='north' if size==240 else 'plains',mode=row['geo'],controls=params) for j in range(n)]
    configured(s,history)
    xp=s.xp
    if frozen:
        s.recipe[:,0,list(LOCI),3]=0.
        s.call('start_life',s.z*s.cap*6,s.recipe,s.pop,s.seeds,s.params,s.pool)
    if row['rule']=='passive' and not frozen:
        s.params[s.w:,PARAM.index('assort')]=1.
    startp=s.host(s.pop[:,:,0]);x=s.host(s.pool[:,:s.cap]).reshape(n,512,NG)
    homes=np.zeros((n,512),'u4');v=np.zeros_like(x);count=np.zeros((n,8),'u4')
    picked=[]
    k=order.shape[1]
    for j in range(n):
        idx=np.flatnonzero((np.arange(s.cap)[None,:]<startp[j,:,None]).ravel())[:size]
        assert len(idx)==size
        dest=order[j,np.arange(size)%k]*64+np.arange(size)//k
        v[j,dest]=x[j,idx];homes[j,dest]=idx.astype('u4')+np.uint32(1<<31)
        count[j]=np.bincount(dest//64,minlength=8)
        picked.append(x[j,idx])
    s.pop[:,:,0]=xp.asarray(count)
    s.pool[:,:s.cap]=xp.asarray(v.reshape(-1,s.cap,NG))
    s.homes=xp.asarray(homes)
    assert (count.sum(1)==size).all() and ((count>0).sum(1)==k).all()
    return base,count,digest(np.stack(picked))
class FinalTape(Endpoints):
    def __init__(self,depth):
        self.depth=depth;self.saved=None
    def __call__(self,s):
        if s.index==self.depth:self.saved=s.pool.copy()
        super().__call__(s)
def get_bu(s,r,n,start=0,depth=DEPTH,examples=False):
    t0=perf_counter()
    begin,initial,stamp=initialize_bu(s,r,n,start)
    tape=FinalTape(depth)
    tx=display0=display_bu(depth)
    res=s.run(tx,depth+1,keep=True,visit=tape)
    t1=perf_counter()
    d,q,dur=s.drops(tape.saved,depth)
    end=res['snapshot'][-1,:,:,FIELDS['focal.n']].sum(1).astype('u4')
    assert np.array_equal(q[:,-1,:,0],np.broadcast_to(end[:,None],(n,8)))
    assert d[end==0].sum()==0
    fields=trim(s,res,[FIELDS[k] for k in TRAJECTORY],())
    rec,quality=summarize(s,res,CUTS if depth==DEPTH else np.array([0,depth+1]))
    out=fields|rec|dict(start=initial,marks=d,squares=q[...,0],distinct=q[...,1].astype('u2'))
    if depth==DEPTH:
        out['derived']=tape.out
        for k in LOCI:
            col=AG[k];target=fields['adult'][:,FIELDS['focal.'+col]]
            np.testing.assert_allclose(target,d[:,0,DROP_COL.index(col)]*end,rtol=1.e-12,atol=1.e-10)
        np.testing.assert_allclose(tape.out[:,8],d[:,0,19]*end,atol=1.e-11)
        np.testing.assert_allclose(tape.out[:,9],d[:,0,20]*end,atol=1.e-11)
    pre=s.host(s.parents[:depth]).astype('u4') if examples else None
    if examples:
        out['example']=pre[:,:min(3,n)]
        out['home']=s.host(s.homes[:min(3,n)])
    qc=res['qc']
    meta=dict(start=begin,end=begin+n-1,autopsy=dur,origins=stamp,rep=n,n=n,turns=24,capacity=64,steps=depth+1,
       max_err=qc[...,7:12].max((0,1,2)).tolist(),breeders=qc[...,:4].sum((0,1,2)).tolist(),
       trace=quality,world_s=t1-t0,gpu_s=perf_counter()-t0,adults=int(end.sum()),replayed=int(qc[...,0].sum()),
       markers=int(qc[...,0].sum()*(DROPS-1)*8))
    return out,meta
def display_bu(depth):return [0,15,79,175,263] if depth==DEPTH else [0,depth]
