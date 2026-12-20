"""BP9. Direction-dependent static resistance inside evolving communities."""
from sweep_repeat import *
import contact_sweep as geom
from parallel_mouth import changer
import contact_socp as sc
from contact_panel import limits
PRESS=BP7/'feedback'
APPEND=['swept','anatomical','tight','mouth','both','extra','fallback','strength']
RULES=['sweep','anatomy','able','needs','expense']
def expand_load(t,c,d):
    s=expand(t,c,d)
    def replace(a,b):
        nonlocal s
        assert s.count(a)==1,(a,s.count(a))
        s=s.replace(a,b)
    replace('totals+8*(2*z+k)','totals+16*(2*z+k)')
    replace('int level=-1,certified=-1','int flags=0,level=-1,certified=-1')
    replace('level=arc.status[address];','''level=arc.status[address];
            if(level>=0){flags=level;level&=7;}''')
    replace('R *q=arc.queue+ptr*12;', 'R *q=arc.queue+ptr*29;')
    replace('q[11]=address;','''q[11]=address;q[12]=slot;q[13]=b.s;q[14]=b.al;
                   q[15]=low(b.am,low(b.ag*SQ(b.am),POW(b.bone,1.5)));
                   q[16]=bite.force;q[17]=pull(b,w.score)*p[C_CONTACT];
                   Words f0=blocks(s,104+8*t);
                   q[18]=9.80665*v.mass*(.061+.047*v.flight+.029*v.defense)*(.78+.44*uniform(f0.a))*p[C_OPPOSE];''')
    replace('INCREASE(arc.counts+level);','''INCREASE(arc.counts+level);
    for(int k=0;k<8;++k)if(flags&(8<<k))INCREASE(arc.counts+8+k);''')
    replace('R total=bite.force+hand;','R total=bite.force+((mode<4||(flags&1024))?hand:0.);')
    replace('int *status,const R *queue,int n){','int *status,R *queue,U *counter,int *indices,int n){')
    replace('const R *q=queue+i*12;','R *q=queue+i*29;')
    replace('status[(int)q[11]]=g.level;','''status[(int)q[11]]=g.level;
   if(g.level==5){
       q[19]=g.level;q[20]=g.tooth;q[21]=g.bend;q[22]=g.side;
       q[23]=g.lowtooth;q[24]=g.lower;
       q[25]=g.angle_c;q[26]=g.angle_s;q[27]=g.vx;q[28]=g.vy;
       U ptr=INCREASE(counter);
       indices[ptr]=i;
   }''')
    return changer(s,1)
@lru_cache(maxsize=3)
def load_functions(turns,cap,d,dev):
    code=expand_load(turns,cap,d)
    names=KERNELS+['allele_probability','transmission','gate_batch']
    code2=geom.base_bt()+'\n'+(ROOT/'src/load_gates.h').read_text()
    if dev:
        result=dict(zip(names,gpu(code,names)))
        result['load_checkpoint']=gpu(code2,['load_checkpoint'])[0]
        return result
    lib=cpu(code);h=cpu(code2)
    result={k:getattr(lib,k) for k in names}
    result['load_checkpoint']=h.load_checkpoint
    for v in result.values():v.restype=None
    return result
def encode(rule,strict,teeth,both,recheck=True):
    extra=both and not teeth
    paid=rule==0 or (strict and (rule in (1,4) or (rule==2 and both) or (rule==3 and extra)))
    strength=paid and (rule!=4 or extra)
    return 8+16*(strict>0)+32*(strict>1)+64*teeth+128*both+256*extra+512*recheck+1024*bool(strength)+(5 if paid else 4)
def independent_load(a,direction,mu,rule):
    # Each row stores 3 xyz positions, 3 normals, 3 scalar force budgets,
    # the three positive-side torque gradients, and normalized capacities.
    r=a[:9].reshape(3,3)
    n=a[9:18].reshape(3,3)
    T=a[21:30].reshape(3,3)
    tor=np.stack([T,T*[1,-1,1]])
    x=dict(coordinates=r[None],inward=n[None],caps=a[18:21][None])
    G,c=sc.load_case(x,0)
    d=sc.DIRECTION[direction]
    m=sc.solve(G[:,:12],mu,c[:4],d)
    b=sc.solve(G,mu,c,d,limits=limits(G,tor,a[30:33]))
    for q in (m,b):
        if not np.isfinite(q).all() or q[2:5].max()>1.e-6 or q[6:].sum()<1:raise ArithmeticError(q)
    # If jaw status is unresolved do not credit a hand-exclusive improvement.
    unknown=not(m[0]>1.000001 or m[1]<.999999) or not(b[0]>1.000001 or b[1]<.999999)
    arm=b[0]>1.000001
    mouth=m[0]>1.000001
    code=encode(rule,int(a[33]),bool(mouth),bool(arm))
    if m[1]>=.999999 and not mouth:
        code&=~256
        if rule in (3,4):code&=~1024
        if rule==3:code=(code&~7)|4
    return int(code),np.r_[a,code,m,b,unknown]
class Physical(Replay):
    req_width=29
    def __init__(self,case='broad',device=True,cells=KEYS,cap=64,turns=24):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells);self.warp=1
        assert geom.vol.CONFIG[case][0]=='basis'
        self.kernels=load_functions(turns,cap,self.d,device)
        self.geo=shape_files(case,device,False)
        self.bone,self.cloud=geom.inputs_bt(device)
        self.set_policy('sweep')
        self.sync()
    def set_policy(self,policy,direction='axial',mu=1.):
        self.rule=RULES.index(policy)
        self.orientation=direction
        self.mu=mu
        self.therapy=self.xp.asarray(np.r_[sc.DIRECTION[direction][[0,2]],mu,self.rule],dtype='f8')
    def store_events(self,limit=0,step=1):
        super().store_events(limit,step)
        xp=self.xp
        self.total=xp.zeros((self.steps,self.w,self.d,2,16),'u4')
        self.order=xp.empty(self.queue_max,'i4')
        self.pushed=xp.zeros(1,'u4')
        self.delay=xp.zeros(1,'u4')
        self.returned=xp.empty((4096,35),'f8')
        self.fallback=[]
        self.extra_calls=0
    def attend(self,m):
        self.pushed.fill(0)
        FreeUse.call(self,'gate_batch',m,self.state,self.req,self.pushed,self.order)
        n=int(self.host(self.pushed)[0])
        if not n:return
        self.extra_calls+=n
        self.delay.fill(0)
        FreeUse.call(self,'load_checkpoint',n,self.req,self.state,self.bone,self.cloud,self.order,self.therapy,
                    self.delay,self.returned,len(self.returned))
        k=int(self.host(self.delay)[0])
        if k:
            if k>len(self.returned):raise OverflowError(k)
            rows=self.host(self.returned[:k])
            for r in rows:
                code,row=independent_load(r,self.orientation,self.mu,self.rule)
                self.state[int(r[34])]=code
                self.fallback.append(np.r_[self.index,row])
    def export(self):
        counts,ev=super().export()
        U=counts[...,8:]
        assert (U[...,1]<=U[...,0]).all() and (U[...,2]<=U[...,1]).all()
        assert (U[...,4]<=U[...,1]).all() and (U[...,3]<=U[...,4]).all()
        assert (U[...,5]<=U[...,4]-U[...,3]).all()
        assert (U[...,7]<=counts[...,5]).all()
        assert U[...,6].sum()<=len(self.fallback)
        if self.rule==4:assert np.array_equal(U[...,1],counts[...,5])
        if self.rule==3:assert np.array_equal(U[...,5],counts[...,5])
        if self.rule==2:assert np.array_equal(U[...,4],counts[...,5])
        if self.rule==1:assert np.array_equal(U[...,1],counts[...,5])
        if self.rule==0:assert np.array_equal(U[...,0],counts[...,5])
        self.addition=U
        return counts[...,:8],ev
def prep(s,r):
    s.set_policy(r.get('policy','sweep'),r.get('direction','axial'),r.get('mu',1.))
def archive_load(s,h,n,frequency,offset=0):
    out,meta=collect(s,h,n,frequency,offset)
    a=s.addition
    assert not a[:,:,:,1].any()
    events=a[:,:,:,0].sum(2,dtype='u4').transpose(1,0,2)
    out.update(strength=events,rechecks=np.array(s.fallback,dtype='f8').reshape(-1,54))
    meta.update(call_count=s.extra_calls,rechecks=len(s.fallback))
    s.addition=None
    return out,meta
