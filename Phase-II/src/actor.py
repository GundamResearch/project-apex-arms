"""Controlled one-step, one-lineage interventions without changing resident history."""
from bounded import rewrite
from branches import *
from world_score import safe
ACT=BH/'actor'
LABELS=['present','copies','parent','born_from_source','continuous','region','index','F','R','S','B','gain','memory','receive']+OBS+[
   'has_partner','partner_rate','partner_kg','partner_kill','partner_matched',
   'removed','edible','shared_total','F_rate','R_rate','S_rate','B_rate']
assert len(LABELS)==len(set(LABELS))==64
COL={k:i for i,k in enumerate(LABELS)}
PROBES=['base','cost','social','learning','fake','shift','gain','retain','prefer','persist','detour','receive']
def build(t,c,d):
    code=rewrite(program(('assay.h','arena.h','ledger.h','snapshot.h','transmit.h','actor.h'),
               False,t,c,d,'#define SEATWIDTH 64\n'))
    # C_ASSORT is absent from the original ledger and behaviour. Never change both actors.
    assert code.count('C_ASSORT')==4
    def one(a,b):
        nonlocal code
        if code.count(a)!=1:raise RuntimeError((a,code.count(a)))
        code=code.replace(a,b)
    one('Agent v[WIDTH]={0};','Agent v[WIDTH]={0};const R *personal[WIDTH];')
    one('prepare_actor(&v[j],genome,slot%CAP+j<(int)nn[k],keys+2*w,z,gen,slot+j,e,h,p);',
     '''int treated=(k==0 && (int)p[C_ASSORT]==1+(z%DEM)*CAP+slot+j);
       personal[j]=p+(treated?NP*(patches/DEM):0);
       prepare_actor(&v[j],genome,slot%CAP+j<(int)nn[k],keys+2*w,z,gen,slot+j,e,h,personal[j]);''')
    one('hunt(&v[j],t,n0,n1,prey,p,h,shape','hunt(&v[j],t,n0,n1,prey,personal[j],h,shape')
    one('absorb(&v[0].m,q[0],b,v[0].gene,p);','absorb(&v[0].m,q[0],b,v[0].gene,personal[0]);')
    one('absorb(&v[j].m,q[j],q[1-j],v[j].gene,p);','absorb(&v[j].m,q[j],q[1-j],v[j].gene,personal[j]);')
    return code
@lru_cache(maxsize=8)
def kernelset(t,c,d,device,vector):
    code=build(t,c,d)
    n=KERNELS+['choose_seat','rewrite_seat','reset_plants','read_seat']
    if device:return dict(zip(n,gpu(code,n)))
    x=cpu(code,vector)
    out={k:getattr(x,k) for k in n}
    for k in out:out[k].restype=None
    return out
class Seats(Simulator):
    def __init__(self,turns=24,cap=64,case='trunk',cells=KEYS,device=True,vector=True):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=kernelset(turns,cap,self.d,device,vector)
        self.geo=shape_files(case,device,False);self.sync()
    def allocate(self,worlds,clock=1):
        super().allocate(worlds,clock)
        self.params=self.xp.concatenate((self.params,self.params))
        self.slot=self.xp.empty(self.w,'i4')
        self.founder=self.xp.asarray(G0)
        self.preyref=self.xp.asarray(np.r_[H0,H1])
        return self
    def pick(self):
        self.call('choose_seat',self.w,self.seeds,self.pop,self.index,self.slot)
    def apply(self,rule):
        self.call('rewrite_seat',self.w,self.slot,self.grown,self.pool,self.pop,self.params,rule,self.founder)
    def patch(self,kind):
        self.call('reset_plants',self.w*4*self.cap,self.slot,self.grown,self.pool,self.pop,self.preyref,kind)
    def read(self,answer):
        self.call('read_seat',self.w,self.slot,self.pool,self.pop,self.road[self.index//self.clock],
                  self.cdf,self.fert,self.report,self.bill,answer)
def treatment(base=0.,cost=1.,social=1.,learning=1.,fake=0.,shift=0.,gain=-10.,retain=-10.,prefer=-10.,persist=-10.,detour=-10.,receive=-10.):
    return [base,cost,social,learning,fake,shift,gain,retain,prefer,persist,detour,receive]
def conditions(full=True):
    df=dict(resident=treatment(),low=treatment(shift=-.06),high=treatment(shift=.06),
             silent=treatment(social=0.),silentlow=treatment(social=0.,shift=-.06),silenthigh=treatment(social=0.,shift=.06),
             learn_off=treatment(learning=0.),wrong=treatment(fake=1.),innate=treatment(gain=0,retain=0,receive=0))
    for gain in [0.,.06,.12,.24,.48,.75]:
        k='fit%02d'%int(round(gain*100))
        df[k]=treatment(gain=gain,retain=.50,receive=.16)
        if gain in (.06,.24):
            df[k+'_free']=treatment(gain=gain,retain=.50,receive=.16,cost=0.)
            df[k+'_alone']=treatment(gain=gain,retain=.50,receive=.16,social=0.)
            df[k+'_half']=treatment(gain=gain,retain=.50,receive=.16,cost=.5)
            df[k+'_reference']=treatment(gain=gain,retain=.50,receive=.16,base=1)
    for prefix,options in [
            ('fit24_off',dict(learning=0.)),('fit24_wrong',dict(fake=1.)),
            ('fit24_distant',dict(receive=0.)),('fit24_long',dict(retain=.85)),
            ('fit24_short',dict(retain=.15)),('fit24_social',dict(receive=.7))]:
        df[prefix]=treatment(**(dict(gain=.24,retain=.50,receive=.16)|options))
    df['base_off']=treatment(gain=0,retain=0,receive=0,base=1)
    for prefer in (1.,-1.):
        tag='pick_large' if prefer>0 else 'pick_small'
        df[tag]=treatment(gain=0.,retain=0.,receive=0.,prefer=prefer)
    keys=['resident','low','high','fit06','fit24','innate','fit24_off','fit06_reference','fit24_reference','base_off']
    cases=[(0,k,t) for k,t in df.items()]
    if full:cases.extend((mask,k,df[k]) for mask in range(1,4) for k in keys)
    return cases
class Readout:
    def __init__(self,s,times,rows,verify=False):
        self.times={int(k):i for i,k in enumerate(times)}
        self.data=s.xp.empty((len(times),len(rows)+1,s.w,len(LABELS)))
        self.test=s.xp.empty((len(times),len(rows),s.w,s.d,len(QCOLS)))
        self.operation=s.xp.asarray([a[2] for a in rows])
        self.masks=[a[0] for a in rows]
        self.count=0
        self.verify=verify
    def __call__(self,s):
        if s.index not in self.times:return
        i=self.times[s.index];s.pick()
        s.grown[...]=s.pool
        saved=s.weight.copy()
        if self.verify:saved_fert=s.fert.copy()
        mask=0
        y=self.data[i]
        s.read(y[0])
        for k,m in enumerate(self.masks):
            if m!=mask:s.patch(m);mask=m
            s.apply(self.operation[k])
            s.feed(self.test[i,k])
            s.read(y[k+1])
        if mask:s.patch(0)
        s.apply(self.operation[0])
        s.params[:,PARAM.index('assort')]=0.
        s.feed()
        if not bool((saved==s.weight).all()):raise RuntimeError('recovery')
        if self.verify:
            assert bool((s.fert==saved_fert).all()) and bool((s.pool==s.grown).all())
        self.count+=1
    def unpack(self,s):
        assert self.count==len(self.times)
        y=s.host(self.data)
        assert np.isfinite(y).all()
        np.testing.assert_array_equal(y[:,0],y[:,1])
        assert not np.any(y[:,0,:,1:]*(1-y[:,0,:,0:1]))
        d=s.host(self.test)
        assert np.isfinite(d).all()
        error=d[...,7:12].max((0,1,2,3))
        if error.max()>1.e-9:raise FloatingPointError(error)
        assert np.all(d[:,0:1,:,:,:4]==d[...,:4])
        np.testing.assert_array_equal((np.sum(d[:,0,:,:,0],axis=2)>0).astype('d'),y[:,0,:,0])
        return dict(values=y[:,1:].transpose(2,0,1,3)),dict(probe_error=error.tolist(),
                   probe_breeders=d[...,:4].sum((0,1,2,3)).tolist())
