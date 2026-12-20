"""CJ. Experiential tests on CH2 donors. No births during the assay."""
from evasion_panel import *
from blind import CJ,anonymous,high_word
from lineage import H0,H1
from numpy.polynomial.legendre import leggauss
STAGES_CJ=(31,127,247)
SOURCES=[(p,k) for p in ('active','paid_B') for k in LINK]
BRANCH=['M','A','F','B','C','S']
PLAYER='count seen matches late late_match chase strikes provisional direct carrion need adequacy fertility work harm deploy defended tickets'.split()
STRIKES='favoured opposite gross_favoured gross_opposite focal_favoured focal_opposite prey_credit'.split()
CREDITS='unique base fee_plus fee_minus flat_plus flat_minus sum_plus sum_minus fresh flat_fresh focal flat_focal mean variance'.split()
def code_cj():
    s=text_ch()
    def one(old,new):
        nonlocal s
        if s.count(old)!=1:raise KeyError((old,s.count(old)))
        s=s.replace(old,new)
    one('typedef struct { R q[4]; } Memory;','typedef struct { R q[8]; } Memory;')
    one('for(int i=0;i<4;++i)m->q[i]*=keep;', 'for(int i=0;i<8;++i)m->q[i]*=keep;')
    one('vegetation1,bias;','vegetation1,bias; int marker;')
    one('x.bias=g[5];','x.bias=g[5];x.marker=(int)g[6];')
    one('best_value(m,1)-best_value(m,0)','best_value(m,1+2*c.marker)-best_value(m,2*a.marker)')
    one('w.micro=best;','w.micro=best;w.feedback=(best==anchor?1.:-1.);w.site=v.marker;')
    one('R mem=m.q[2*j+1]-m.q[2*j];','int markbank=2*j+4*v.marker;\n R mem=m.q[markbank+1]-m.q[markbank];')
    one('w.learned=m.q[2*j+route];','w.learned=m.q[markbank+route];')
    one('m.arm=w.prey*2+w.route;','m.arm=w.prey*2+w.route+4*w.site;')
    one('R *claim,R *specimen,int others','R *claim,R *specimen,int *direction,int others')
    one('R *returns,R *specimens,U *hits','R *returns,R *specimens,int *directions,U *hits')
    one('specimens+r,nn[1-k]','specimens+r,directions+r,nn[1-k]')
    one('score_event(&a->acc,w,t);','*direction=w.stage==4?(int)w.feedback:0;\n score_event(&a->acc,w,t);')
    return s+(ROOT/'src/anonymous.h').read_text(encoding='utf8')
@lru_cache(maxsize=2)
def kernels_cj(dev):
    s=code_cj()
    names=KERNELS+['allele_probability','transmission','handling_stats','review_handling','cc_toggle','ch_other',
           'ch_stats','cj_settle','cj_scores']
    if dev:return dict(zip(names,gpu(s,names)))
    lib=cpu(s,True);y={k:getattr(lib,k) for k in names}
    for k in y:y[k].restype=None
    return y
class Receivers(Escape):
    def __init__(self,device=True):
        super().__init__(device)
        self.kernels=kernels_cj(device)
        x,w=leggauss(8)
        self.GH=self.xp.asarray(np.r_[(1.+x)/2,w/2])
    def allocate(self,*args,**kwargs):
        super().allocate(*args,**kwargs)
        self.directions=self.xp.zeros(self.victim.shape,dtype='i4')
        self.geo=self.geo+[self.directions]
        self.score=self.xp.empty((self.w,self.d,2,len(PLAYER)))
        self.struck=self.xp.empty((self.w,self.d,2,len(STRIKES)))
        self.coeff=self.xp.empty((self.w,self.d,2,len(CREDITS)))
        return self
    def assay(self,paid=False,borrow=False,settle=False,log=None):
        self.params[:,PARAM.index('bridge')]=float(borrow)
        self.params[:,PARAM.index('learning')]=float(not paid)
        self.feed(log)
        self.call('cj_scores',self.z,self.pop,self.report,self.victim,self.directions,self.claim,
                  self.specimens,self.forage,self.encounters,self.weight,self.params,self.score,self.struck,
                  cooperative=2*self.cap)
        if settle:
            self.call('cj_settle',self.z*2,self.pop,self.pool,self.params,self.struck,self.GH,self.coeff,cooperative=2*self.cap)
        return self.score,self.struck,self.coeff if settle else None
def frozen_cohort(s,gen):
    # Conservative copy of active and inactive rows. Fill inactive by zero already guaranteed by recruit.
    n=s.host(s.pop)
    return dict(n=n,prey=s.host(s.pool[:,2*s.cap:,:6]).reshape(s.w,s.d,2,s.cap*2,6),
         hunters=s.host(s.pool[:,:s.cap*2]).reshape(s.w,s.d,2*s.cap,-1))
def collect(s,n,off,policy,link,steps=STAGES_CJ,block=250,strict=True):
    h=condition_ch(block=block);s.current=h;s.select(policy,link)
    setup(s,h,n,off,'enabled')
    donors={}
    def remember(a):
        if a.index in steps:donors[a.index]=frozen_cohort(a,a.index)
    z=s.run([0],finish=264 if strict else max(steps)+1,visit=remember)
    note=dict(n=n,off=off,policy=policy,link=link,numerical=float(z['qc'][...,7:12].max()),updates=s.index)
    if strict:
        stat,summary=summary_ch(s.host(s.evasion))
        v=np.stack([stat[a:b].mean(0) for a,b in SLICES.values()],axis=1)
        part=off//512*512;f=file_ch('main',0,policy,link,part)
        m=get(f.with_suffix('.json'))
        assert m['design']==sha(CH/'main'/'design.json') and sha(f)==m['sha']
        assert m['seed']==SEED+100000*block+part and off+n<=part+512 and block==250
        slab=slice(off-part,off-part+n)
        with np.load(f) as r:
            np.testing.assert_array_equal(r['terminal'][slab],z['terminal'])
            np.testing.assert_allclose(r['evo'][slab],v,atol=1.e-12,rtol=1.e-13)
            note.update(source=f.name,diff=float(abs(r['evo'][slab]-v).max()),identity=summary['identity'])
    return donors,note
def set_founders(s,n,off):
    h=condition_ch(block=260,start='wide')
    s.current=h;s.select('active','attached')
    setup(s,h,n,off,'enabled')
    s.test_n=s.pop[...,:2].copy()
    s.test_genes=s.pool[:,:2*s.cap,:].copy()
def load_predators(s,cohort):
    if cohort is None:
        s.pop[...,:2]=s.test_n
        s.pool[:,:2*s.cap,:]=s.test_genes
    else:
        s.pop[...,:2]=s.xp.asarray(cohort['n'][...,:2])
        s.pool[:,:2*s.cap,:]=s.xp.asarray(cohort['hunters'].reshape(s.z,2*s.cap,-1))
def make_panel(d,off,time):
    x=d['prey'];n=d['n'][...,2:].copy()
    mask=np.arange(128)<n[...,None]
    assert (x[~mask]==0).all()
    bias=x[...,5]
    mean=bias.sum(3)/np.maximum(1,n)
    half=np.where(n>0,64,0).astype('u4')
    y=np.zeros((*bias.shape,7));y[...,:5]=np.array([H0,H1])[:,None,:]
    tag=((bias>=mean[...,None])&mask)
    # One independent, uniform order per history, patch and guild. Restrict to occupied slots.
    seed=SEED+264*100000+off
    permutation=np.zeros_like(tag)
    for i in range(len(n)):
        rng=np.random.default_rng(np.random.SeedSequence([seed+i,time]))
        key=rng.random(tag[i].shape)
        order=np.argsort(np.where(mask[i],key,2.),kind='stable')
        permutation[i]=np.take_along_axis(tag[i],order,axis=-1)
    assert np.array_equal(tag.sum(3),permutation.sum(3)) and not permutation[~mask].any()
    return dict(x=x,y=y,n=n,half=half,mask=mask,mean=mean,C=tag,S=permutation)
def play_prey(s,b,which):
    assert which in BRANCH+['zero','one']
    n=b['n']
    x=b['x']
    g=b['y'].copy()
    if which in ('M','zero','one'):
        n=b['half']
        g[...,5]=b['mean'][...,None] if which=='M' else float(which=='one')
    elif which in ('F','B'):g[...,:6]=x
    else:
        g[...,5]=x[...,5]
        if which in ('C','S'):g[...,6]=b[which]
    g[np.arange(128)>=n[...,None]]=0.
    s.pop[...,2:]=s.xp.asarray(n)
    s.pool[:,2*s.cap:,:7]=s.xp.asarray(g.reshape(s.z,4*s.cap,7))
def new_key(s,off,time,repeat,block=261):
    # The simulator also encodes calendar time in the counter, so 16 keys can be reused at three ages.
    seed=SEED+100000*block+off+4096*repeat
    s.seeds[:,0]=s.xp.arange(seed,seed+s.w,dtype='u4')
    s.seeds[:,1]=0
    s.index=time
def check_receipts(scores,strikes,coeff,counts):
    assert np.isfinite(scores).all() and np.isfinite(strikes).all()
    np.testing.assert_array_equal(scores[...,0],counts[...,:2])
    total=scores[...,6].sum(-1)
    np.testing.assert_array_equal(total,strikes[...,:2].sum((-1,-2)))
    assert (scores>=0).all() and (strikes>=-1.e-10).all()
    assert (scores[...,2]<=scores[...,1]).all()
    assert (scores[...,1]<=scores[...,0]*24).all()
    if coeff is not None:
        s=coeff
        assert np.isfinite(s).all()
        assert s[...,13].min()>-1.e-13
        np.testing.assert_allclose((s[...,2:4]*strikes[...,:2]).sum(-1),s[...,0],rtol=1.e-12,atol=1.e-10)
        np.testing.assert_allclose((s[...,4:6]*strikes[...,:2]).sum(-1),s[...,1],rtol=1.e-12,atol=1.e-10)
        for i in [0,1]:
            p=s[...,6+i][strikes[...,i]>0]
            np.testing.assert_allclose(p,1.,atol=1.e-12,rtol=1.e-12)
if __name__=='__main__':
    d,o=collect(Escape(False),1,82120,'active','attached',steps=(0,7),block=262,strict=False)
    for dev in (False,True):
        s=Receivers(dev);set_founders(s,1,82120)
        load_predators(s,None)
        bank=make_panel(d[7],82120,7)
        play_prey(s,bank,'A');new_key(s,82120,7,0)
        out=[s.host(u) for u in s.assay(settle=True)]
        check_receipts(*out,s.host(s.pop))
        for block in out:print(dev,block[0,0,0])
