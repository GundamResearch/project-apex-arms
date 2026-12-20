"""CD. A recording overlay. A role is a sampled parent slot, not a sex.
The label for a coordinate ignores subsequent innovation, but follows the inheritance mask.
"""
from interference_panel import *
from functools import lru_cache
CD=BH/'descent'
AGES_CD=np.array([0,1,8,32,64,132,196,264],dtype='i4')
SIDES=['census','uniform','weighted','pedigree','actual','all_ancestors','unique_founders',
       'per_individual_ancestors','per_individual_unique','mean_distinct_at_locus','mean_inverse_H',
       'one_origin_loci','shadow','mean_distinct_shadow']
PER_TAG=['actual','distinct','ancestor_mean','shadow','distinct_shadow']
NAMES_CD=KERNELS+['allele_probability','transmission','handling_stats','review_handling','cc_toggle','tag_test']
def recording(t=24,c=64,d=8):
    s=cc_text(t,c,d)
    def edit(a,b):
        nonlocal s
        assert s.count(a)==1,a
        s=s.replace(a,b)
    edit('R *jump,int gen,int groups','R *jump,int gen,U *links,int groups')
    edit('int end=k<2?NG:HQ;',r'''if(k==0){
             U *record=links+3*((long long)loc*CAP+ii);
             record[0]=src*CAP+j0;record[1]=src*CAP+j1;record[2]=choose;
          }
          int end=k<2?NG:HQ;''')
    return s+'''
ENTRY void tag_test(const R *pool,const U *pop,const R *alleles,const U *children,
               const U *links,const R *weights,const R *road,U *flags,int n){
 LOOP(n){
    int loc=i/CAP,w=loc/DEM,within=loc%DEM,j=i%CAP;
    if(j<(int)children[4*loc]){
        const U *q=links+3*(long long)i;
        U bad=0;
        if(q[0]/CAP!=q[1]/CAP||q[0]/CAP>=DEM)bad|=1;
        if(!bad&&!(road[(w*DEM+q[0]/CAP)*DEM+within]>0.))bad|=2;
        for(int r0=0;r0<2&&!bad;++r0){
            int home=w*DEM+q[r0]/CAP;
            if(q[r0]%CAP>=pop[4*home]||!(weights[home*CAP+q[r0]%CAP]>0.))bad|=4;
        }
        for(int g=0;g<NG&&!bad;++g){
            int parent=q[1-((q[2]>>g)&1u)];
            int offset=(w*DEM+parent/CAP)*SPACE+parent%CAP;
            if(pool[(long long)offset*NG+g]!=alleles[(long long)i*NG+g])bad|=8;
        }
        flags[i]=bad;
    }
 }
}
'''
@lru_cache(maxsize=3)
def log_kernel(t,c,d,device,vector):
    code=recording(t,c,d)
    if device:return dict(zip(NAMES_CD,gpu(code,NAMES_CD)))
    lib=cpu(code,vector)
    ks={v:getattr(lib,v) for v in NAMES_CD}
    for k in ks:ks[k].restype=None
    return ks
class Descendants(Interference):
    def __init__(self,device=True,vector=True):
        # Avoid a duplicate compile of the uninstrumented module.
        self.cells=tuple(KEYS);self.turns=24;self.cap=64;self.case='trunk';self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=log_kernel(24,64,self.d,device,vector)
        self.base_geo=cm.shape_files('trunk',device,False)
        self.hand_data=[self.xp.asarray(a) for a in tables_m()]
        self.sync()
        self.policy='whole'
    def allocate(self,worlds,clock=1):
        super().allocate(worlds,clock)
        assert self.d==8 and clock==1
        sh=(self.steps,self.w,self.d*self.cap)
        self.link=self.xp.zeros(sh+(3,),'u4')
        self.odds=self.xp.zeros(sh,'f8')
        self.bad=self.xp.zeros(sh,'u4')
        return self
    def call(self,k,size,*a,**kw):
        if k=='recruit':a=a+(self.link[self.index],)
        return super().call(k,size,*a,**kw)
    def evolve(self):
        t=self.index
        super().evolve()
        self.odds[t]=self.chance.reshape(self.w,-1)
        self.call('tag_test',self.z*self.cap,self.grown,self.babies,self.pre,self.pop,self.link[t],self.chance,
            self.road[t],self.bad[t])
    def ledgers(self,x):
        bad=self.host(self.bad[:self.index])
        assert not bad.any(),np.unique(bad)
        c=np.vstack([x['qc'][:,:,:,0],x['terminal'][None,:,:,0]]).astype('u4')
        n=self.host(self.odds[:self.index])
        total=n.reshape(self.index,self.w,self.d,self.cap).sum(-1)
        assert np.max(abs(total-np.rint(total)))<1.e-12 and n.min()>=0. and total.max()<=1.00001
        return [np.ascontiguousarray(y.swapaxes(0,1)) for y in (c,self.host(self.link[:self.index]),n)]
def ancestry_run(sim,h,n,start,policy='whole',a='enabled',all_steps=False,callback=None):
    sim.current=h
    sim.policy=policy
    key=setup(sim,h,n,start,a)
    founders=sim.host(sim.pool[:,:64,:]).copy().reshape(n,512,28)
    x=sim.run(np.arange(264) if all_steps else HISTORY,keep=True,visit=callback)
    r,check=account_all(sim,x)
    o=sim.host(sim.receipts)
    err=reconcile(sim,x,o);v=check_market(sim,x,o)
    c,link,w=sim.ledgers(x)
    stats=dict(seed=key,n=n,policy=policy,access=a,params=h,budget=err,checks=check,
        parents=int(2*c[:,1:].sum()),character_draws=int(28*c[:,1:].sum()),
        consumers=x['qc'][...,:4].sum((0,1,2)).astype('i8').tolist(),
        max_err=x['qc'][...,7:12].max((0,1,2)).tolist())
    index=HISTORY if all_steps else np.arange(len(HISTORY))
    test=x['snapshot'][index].sum(2)[:,:,[FIELDS[k] for k in TAKE]].transpose(1,0,2).astype('f4')
    records=dict(founders=founders,c=c,link=link,w=w)
    other=dict(terminal=x['terminal'].astype('u2'),trend=test,initial=r['initial'],end=r['endpoint'],
        claims=o.sum(0),market=v.sum(2).sum(0))
    if all_steps:other.update(snapshot=x['snapshot'],receipts=o,transfer=v,genes=x['genes'])
    return records,other,stats
if __name__=='__main__':
    cases=[conditions_cc(block=251),conditions_cc(block=251,guild='H0')]
    for dev in [False,True]:
        q=Descendants(dev)
        for h in cases:
            t=perf_counter()
            b,u,k=ancestry_run(q,h,2,91000)
            print(dev,h['guild'],perf_counter()-t,b['c'][:,-1].sum(1),k,flush=True)
