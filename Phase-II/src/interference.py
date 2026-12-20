"""CC. Actual credited withdrawals can be received by the other predator guild."""
from motor_world import *
from dataclasses import replace
from time import perf_counter
import os,json
import community as cm
import motor_world
from windows_apex import VAULT
CC=BH/'interference'
MARKET=['withdrawal','with_small','defended','given','taken','take_small','occupants']
POL=['whole','disabled','silent']
def cc_text(t=24,c=64,d=8):
    src=motor_world.assembly(t,c,d)
    def one(a,b):
        nonlocal src
        if src.count(a)!=1:raise KeyError((a,src.count(a)))
        src=src.replace(a,b)
    one('R *claim,int others,const R *cfg','R *claim,R *specimen,int others,const R *cfg')
    one('if(w.stage==4)challenge(&w,a->gene,a->b,w.prey?B:A,a->s,t,others,cfg,supply,loci,a->note);',
        '''*specimen=0.;
 if(w.stage==4){
    R before=w.meat,covered=a->note[9];
    challenge(&w,a->gene,a->b,w.prey?B:A,a->s,t,others,cfg,supply,loci,a->note);
    *specimen=(before-w.meat)-(a->note[9]-covered);
 }''')
    one('R *returns,U *hits','R *returns,R *specimens,U *hits')
    one('claim+r,nn[1-k],cfg','claim+r,specimens+r,nn[1-k],cfg')
    one('U *weight,R *bill,int patches){','''U *weight,R *bill,const R *mark,R *market,const R *alpha,
   const U *presskeys,int pressgen,int patches){''')
    one('COMMON R A[PRED],B[PRED],C[PRED],credit[PREY];',
        'COMMON R A[PRED],B[PRED],C[PRED],credit[PREY],XF[PRED],XS[PRED],XP[PRED];')
    one(decimal('R paid=0.,want=0.,small=0.;'),decimal('R paid=0.,want=0.,small=0.,outgo=0.,outsmall=0.,safefood=0.;'))
    one('if(m<PRED)small+=u;', '''if(m<PRED)small+=u;
                R shift=mark[ix]*credit[m];
                outgo+=pos(shift);safefood+=pos(-shift);
                if(m<PRED)outsmall+=pos(shift);''')
    part=decimal((ROOT/'src/interference.h').read_text(encoding='utf8'))
    one('A[ii]=paid;B[ii]=want;C[ii]=small;', 'A[ii]=paid;B[ii]=want;C[ii]=small;XF[ii]=outgo;XS[ii]=outsmall;XP[ii]=safefood;')
    one('SUM3(A,B,C)\n   R residue=',part+'\n   SUM3(A,B,C)\n   R residue=')
    src+='''
ENTRY void cc_toggle(R *pool,R *cache,int n){
 LOOP(n){
   R *row=pool+((long long)(i/CAP)*SPACE+i%CAP)*NG;
   R *scratch=cache+(long long)i*3;
   for(int q=0;q<3;++q){
     int j=q<2?19+q:24;
     R y=row[j];row[j]=scratch[q];scratch[q]=y;
   }
 }
}
'''
    return src
@lru_cache(maxsize=4)
def cc_kernels(t,c,d,device,vector):
    src=cc_text(t,c,d)
    names=KERNELS+['allele_probability','transmission','handling_stats','review_handling','cc_toggle']
    if device:return dict(zip(names,gpu(src,names)))
    lib=cpu(src,vector)
    values={k:getattr(lib,k) for k in names}
    for k in values:values[k].restype=None
    return values
def conditions_cc(rom=1.5,label='mixed',block=211,guild='HR',force='historic',mode='native',dividend=1.,lottery=False,
              envelope='full',delay=1.,load_code=-1,extras=None,**params):
    h,r=GUILD[guild]
    c=setting0(rom,envelope,label,block,load_code=load_code,herb=h,rival=r,**(
         dict(rival_axis=1. if r=='evolving' else 0.,threat=-1.)|params))
    return c|dict(guild=guild,force=force,mode=mode,dividend=dividend,lottery=lottery,delay=delay,extras=extras or {})
class Interference(Motor):
    def __init__(self,device=True,turns=24,cap=64,case='trunk',cells=KEYS,vector=True):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=cc_kernels(turns,cap,self.d,device,vector)
        self.base_geo=cm.shape_files(case,device,False)
        self.hand_data=[self.xp.asarray(a) for a in tables_m()]
        self.sync()
        self.policy='whole'
    def allocate(self,worlds,clock=1):
        h=self.current
        def convert(w):
            p=dict(w.controls)|h['extras']
            return replace(w,force=h['force'],mode=h['mode'],controls=tuple(sorted(p.items())))
        super().allocate([convert(w) for w in worlds],clock)
        self.cache=self.xp.zeros((self.z,self.cap,3),'f8')
        self.specimens=self.xp.empty_like(self.claim)
        self.geo=self.geo+[self.specimens]
        self.transfer=self.xp.empty((self.steps,self.w,self.d,2,len(MARKET)),'f8')
        self.form=self.xp.asarray(np.tile([float(h['dividend']),float(h['lottery'])],(self.w,1)))
        assert self.policy in POL and 0<=h['dividend']<=1.
        self.treatment(dict(learning=float(self.policy!='disabled'),neuraldelay=h['delay']))
        return self
    def call(self,k,size,*a,**kw):
        if k=='account':
            a=a+(self.specimens,self.transfer[self.index],self.form,self.seeds,self.index)
        return super().call(k,size,*a,**kw)
    def feed(self,log=None):
        if self.policy=='silent':self.call('cc_toggle',self.z*self.cap,self.pool,self.cache)
        super().feed(log)
        if self.policy=='silent':self.call('cc_toggle',self.z*self.cap,self.pool,self.cache)
def check_market(s,x,o):
    n=len(x['qc'])
    v=s.host(s.transfer[:n])
    nn=x['qc'][...,:2]
    assert np.isfinite(v).all() and (v>=0.).all()
    np.testing.assert_array_equal(v[...,6],nn)
    assert (v[...,1]<=v[...,0]+1.e-8).all() and (v[...,5]<=v[...,4]+1.e-8).all()
    np.testing.assert_array_equal(v[...,3],v[...,::-1,4])
    assert not v[...,:6][nn==0].any()
    amount=s.current['dividend']
    np.testing.assert_allclose(v[...,3],v[...,0]*amount*(nn[...,::-1]>0),atol=1.e-10,rtol=0.)
    if s.current['threat']==-1.:
        assert not v[...,:6][nn[...,::-1]==0].any()
    value=v.sum(2)
    assert (value[...,0]<=o[...,13]+1.e-6).all() and (value[...,2]<=o[...,9]+1.e-6).all()
    assert np.max(abs(s.host(s.cache)))==0.
    return v
def one_job(s,h,n,off,policy,access):
    s.policy=policy
    z,m=run_one(s,h,n,off,access)
    # cohort() already checked all ledgers and the transmission identity. Here keep transfer totals.
    v=s.host(s.transfer)
    a=v.sum(2)
    np.testing.assert_array_equal(v[...,3],v[...,::-1,4])
    assert np.isfinite(v).all() and (v>=0.).all()
    assert not v[...,:6][v[...,6]==0.].any()
    if h['threat']==-1.:assert not v[...,:6][v[...,::-1,6]==0.].any()
    else:assert not h['dividend']
    assert np.allclose(v[...,3],v[...,0]*h['dividend'],rtol=0.,atol=1.e-10)
    sums=a.sum(0);claims=z['claims']
    assert (sums[...,0]<=claims[...,13]+.0001).all() and (sums[...,2]<=claims[...,9]+.0001).all()
    np.testing.assert_array_equal(sums[...,6],claims[...,17])
    err=float(np.max(abs(sums[...,3]-sums[...,::-1,4])))
    assert err<1.e-7
    z.update(market=sums,marketpath=a[HISTORY].transpose(1,0,2,3).astype('f4'))
    m.update(mind=policy,market_error=err)
    return z,m
if __name__=='__main__':
    print('chars',len(cc_text()))
    a=Interference(False)
    c=conditions_cc()
    a.current=c
    setup(a,c,4,85000,'enabled')
    x=a.run([0,11],12,keep=True)
    o=a.host(a.receipts[:12]);print(reconcile(a,x,o))
    v=check_market(a,x,o)
    print(v.sum((0,1,2)))
