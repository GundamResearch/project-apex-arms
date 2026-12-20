"""CH. Heritable prey escape with the complete CC2 ledger and two competing hunters."""
from interference_panel import *
CH=BH/'evasion'
KINDS=['active','paid_B','silent_B','paid_F','silent_F']
LINK=['attached','borrowed']
LOCAL=['N','sum','squares','votes','wv','ref','rv','hits','struck','effective','bad','p']
ACCOUNT=['X','W','V','D','Dz','z','strikes','population','alive','no_votes','regions','variance_no_loss','hit_bias']
SLICES={'first':(0,1),'early':(0,32),'late':(232,264),'all':(0,264)}
def text_ch(t=24,c=64,d=8,probe=False):
    src=cc_text(t,c,d)
    def one(a,b):
        nonlocal src
        if src.count(a)!=1:raise KeyError((a,src.count(a)))
        src=src.replace(a,b)
    # These slots are unused in CC. In a CH model they encode borrowing, route
    # discount, binary alternative, sign-flip rate and a mechanical null.
    for label in ('BRIDGE','THERMAL_SIZE','LOCOMOTE','KILL','IMMATURE'):
        assert src.count('C_'+label)==1
    one('vegetation0,vegetation1;','vegetation0,vegetation1,bias;')
    one('x.browse=g[4];','x.browse=g[4];x.bias=g[5];')
    one('g[j+l]=x;', '''if(k>=2&&j+l==5&&config[w*NP+C_LOCOMOTE]>.5)
                 x=uniform(blocks(s,551).a)<.5*(1.+b[0])?1.:-1.;
             g[j+l]=x;''')
    one('int end=k<2?NG:HQ;','int end=k<2?NG:6;')
    one('child[a0]=x;', '''if(k>=2&&a0==5&&p[C_LOCOMOTE]>.5&&uniform(blocks(s,7071).a)<p[C_KILL])x=-x;
                child[a0]=x;''')
    one('Herb B=herbivore(prey+(long long)k1*NG,env,p);','''Herb B=herbivore(prey+(long long)k1*NG,env,p);
 if(p[C_BRIDGE]>.5){
    A.bias=prey[(long long)draw(y.c,n0)*NG+5];
    B.bias=prey[(long long)(2*CAP+draw(y.d,n1))*NG+5];
 }''')
    one('int best=true_site(s,t,j,p,micro.a,micro.b);','''Stream shared_key=s;
 shared_key.id=0xffffffc1u+j;
 int anchor=(blocks(shared_key,11).a>>31)&1;
 if(p[C_FLIP]>.5&&t>=TURNS/2)anchor^=1;
 R bias=p[C_IMMATURE]>.5?0.:v.bias;
 int best=uniform(micro.b)<ABS(bias)?(anchor^(bias<0.)):(int)(micro.a>>31);
 if(best!=anchor)v.speed*=1.-p[C_THERMAL_SIZE];''')
    if probe:
        # Test-only: replace the return on slot zero after its entire first action.
        # Packing: bit 0 profitable approach, 1–2 selected guild plus one, 3–10 offer, 11–18 donor.
        one('score_event(&a->acc,w,t);','''if(t==0){
           int j=w.prey,offer=j==1?k1-2*CAP:k0, donor=j==1?draw(y.d,n1):draw(y.c,n0);
           a->note[0]=(j<0?0:w.micro+2*(j+1)+8*offer+2048*(p[C_BRIDGE]>.5?donor:offer));
        }
        score_event(&a->acc,w,t);''')
        # Otherwise subsequent challenges overwrite this diagnostic.
        one('for(int t=0;t<TURNS;++t){\n       Update q[WIDTH];','for(int t=0;t<1;++t){\n       Update q[WIDTH];')
    return src+'\n'+(ROOT/'src/evasion.h').read_text(encoding='utf8')
@lru_cache(maxsize=8)
def kernels_ch(t,c,d,device,vector,probe):
    src=text_ch(t,c,d,probe)
    names=KERNELS+['allele_probability','transmission','handling_stats','review_handling','cc_toggle','ch_other','ch_stats']
    if device:return dict(zip(names,gpu(src,names)))
    lib=cpu(src,vector)
    values={k:getattr(lib,k) for k in names}
    for k in values:values[k].restype=None
    return values
def condition_ch(label='reference',block=250,z=.8,sigma=.06,fee=0.,binary=False,reverse=.002,mask=False,extras=None,**kw):
    assert -1.<=z<=1. and sigma>=0. and 0<=fee<1. and 0<=reverse<=1.
    if binary:assert sigma==0.
    more=dict(bridge=0.,thermal_size=fee,locomote=float(binary),kill=reverse,immature=float(mask))|(extras or {})
    h=conditions_cc(1.5,label,block,extras=more,**kw)
    return h|dict(z=z,sigma=sigma,fee=fee,binary=binary,reverse=reverse,mask=mask)
class Escape(Interference):
    def __init__(self,device=True,turns=24,cap=64,case='trunk',cells=KEYS,vector=True,probe=False):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=kernels_ch(turns,cap,self.d,device,vector,probe)
        self.base_geo=cm.shape_files(case,device,False)
        self.hand_data=[self.xp.asarray(a) for a in tables_m()]
        self.sync()
        self.select('active','attached')
    def select(self,mode,link):
        assert mode in KINDS and link in LINK
        self.mind=mode
        self.policy={'active':'whole','paid':'disabled','silent':'silent'}[mode.split('_')[0]]
        self.link=link
    def allocate(self,worlds,clock=1):
        super().allocate(worlds,clock)
        self.params[:,PARAM.index('bridge')]=float(self.link=='borrowed')
        if self.mind=='paid_B':self.params[:self.w,PARAM.index('learning')]=0.
        self.spare=self.xp.zeros_like(self.cache)
        self.evasion=self.xp.empty((self.steps,self.w,self.d,2,len(LOCAL)),'f8')
        return self
    def start(self):
        if not self.preparing:
            h=self.current
            self.recipe[:,2:,5,:]=self.xp.asarray([h['z'],-1.,1.,h['sigma']])
        super().start()
    def feed(self,log=None):
        if self.mind=='silent_B':self.call('ch_other',self.z*self.cap,self.pool,self.spare)
        super().feed(log)
        if self.mind=='silent_B':self.call('ch_other',self.z*self.cap,self.pool,self.spare)
        self.call('ch_stats',self.z*2,self.pool,self.pop,self.forage,self.bill,self.weight,self.params,
                 self.evasion[self.index],cooperative=self.cap*2)
def safe_ch(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype='d'),where=b!=0)
def summary_ch(data,binary=False):
    n,u,v,w,z,r,y,k,j,m,bad,p=np.moveaxis(data,-1,0)
    assert np.isfinite(data).all() and not bad.any()
    assert np.array_equal(p,n>0) and ((n>0)==(r>0)).all()
    assert (r>=w).all() and ((k>0)|(r==w)).all()
    if binary:assert np.array_equal(n,v)
    a=safe_ch(u,n);b=safe_ch(v,n)
    X=a*a;W=p-b;V=b-X
    e=float(np.max(abs(m-a)));ex=float(np.max(abs(m*m-X)))
    assert e<=2**-24+np.max(n)*2**-32+2.e-14
    assert min(W.min(),V.min(),X.min())>-1.e-12 and ex<2.e-7
    alive=n.sum(2)
    def weighted(f):return safe_ch(np.sum(n*f,2),alive)
    seen=safe_ch(z,w);ref=safe_ch(y,r)
    d=(seen**2-ref**2)*(w>0)
    shift=(seen-ref)*(w>0)
    total=k.sum(2)
    out=np.stack([weighted(X),weighted(W),weighted(V),weighted(d),weighted(shift),weighted(a),
                 total,alive,alive>0,weighted((w==0)*p),p.sum(2),weighted(1.-ref*ref),
                 safe_ch((j-k*a).sum(2),total)],axis=-1)
    closure=float(np.max(abs(out[...,:3].sum(-1)-out[...,8])))
    assert out.shape[-1]==len(ACCOUNT) and closure<5.e-14
    return out,dict(effect_round=e,effect_repeat=ex,identity=closure,empty_votes=int((w==0).sum()-(n==0).sum()),
         local=int(n.size),observed=int((n>0).sum()),strikes=int(k.sum()),occupied=int((alive>0).sum()),
         zero_hit=int(((total==0)&(alive>0)).sum()),units=int(n.sum()))
def invoke_ch(s,h,mode,link,n,off,retain=False):
    s.select(mode,link)
    start=perf_counter()
    z,m=one_job(s,h,n,off,s.policy,'enabled')
    validate_cc(h,z,m,off,n)
    assert not s.host(s.spare).any() and not s.host(s.cache).any()
    raw=s.host(s.evasion)
    stats,checks=summary_ch(raw,h['binary'])
    assert sum(m['breeders'][2:])==checks['units']
    out={k:z[k] for k in z}
    out['evo']=np.stack([stats[a:b].mean(0) for a,b in SLICES.values()],axis=1)
    out['series_ch']=stats.mean(1)
    out['prey_term']=stats[-1]
    if retain:out['raw_ch']=raw
    m.update(ch=checks,policy_ch=mode,link=link,all_seconds=perf_counter()-start)
    return out,m
if __name__=='__main__':
    print('CH',len(text_ch()),len(text_ch(probe=True)))
    for device in (False,True):
        s=Escape(device)
        h=condition_ch()
        s.current=h
        setup(s,h,2,73021,'enabled')
        s.run([0,5],6)
        v,x=summary_ch(s.host(s.evasion[:6]))
        print(device,v[-1,0,0],x,flush=True)
