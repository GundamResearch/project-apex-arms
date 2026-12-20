"""CS4. Independent contact, individual persistence, regional pulses and the conditional mean.
No change to the random numbers used for encounter outcomes, development or mutation.
"""
from skull_score import *
from community import Simulator
import inspect
MIX=WIDE/'grain'
GRAIN=['event','individual','regional','mean']
def source_g():
    src=source_h()
    assert src.count('C_SMOOTH')==1
    def sub(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    sub('INLINE R penetration(','''INLINE U task_word(Stream s,int t,const R *p){
 Words z=blocks(s,106+8*t);
 // Preserve the leading three bits. The flag in bit 0 is newly assigned.
 U pay=z.b;
 int mode=(int)p[C_BRIDGE];
 if(mode==5)pay=blocks(s,606).b;
 if(mode==6){
   Stream localStream=s; localStream.id=0;
   pay=blocks(localStream,607).b;
 }
 U flag=(mode==7?(p[C_SMOOTH]==1.):(uniform(pay)<p[C_SMOOTH]));
 return (z.a&0xfffffffEu)|flag;
}
INLINE R penetration(''')
    sub('if(p[C_BRIDGE]==3.)u+=','if(p[C_BRIDGE]==3.||(p[C_BRIDGE]>=4.&&(word&1u)))u+=')
    sub('U selector=(p[C_BRIDGE]==1.?0u:blocks(s,106+8*t).a);','U selector=task_word(s,t,p);')
    sub('j.penetration=depthcap*sigmoid(r(3.15)*LN(j.pressure/resist));','''j.penetration=depthcap*sigmoid(r(3.15)*LN(j.pressure/resist));
 if(p[C_BRIDGE]==7.&&p[C_SMOOTH]>0.&&p[C_SMOOTH]<1.){
    R dual=penetration(b,j.depth,p,word|1u,load_factor);
    R other=depthcap*sigmoid(r(3.15)*LN(dual/resist));
    j.penetration=lerp(j.penetration,other,p[C_SMOOTH]);
 }''')
    src+=r'''
ENTRY void graincheck(const R *in,R *out,int n){
 LOOP(n){
    const R *v=in+16*i;R *z=out+5*i;
    R a[NP];a[C_DOSE]=4.;a[C_NICHE]=1.;a[C_SMOOTH]=v[1];a[C_BRIDGE]=v[0]+4.;
    a[C_SHELL]=v[15];a[C_TOOTH]=1.;a[C_PRESSURE]=1.;a[C_GAIT]=1.;
    Stream s={(U)v[2],(U)v[3],(U)v[4],(U)v[5],(U)v[6]};
    U word=task_word(s,(int)v[7],a);
    Body b;b.b=v[8];b.th=v[9];b.s=v[10];b.cl=v[11];b.bite=v[12];b.hook=1.;
    Herb h;h.logm=v[13];h.defense=v[14];
    Life l;l.neck=1.;
    Jaw j=tooth(b,l,h,a,word,change(b.b,a));
    z[0]=word&1u;z[1]=word>>29;z[2]=j.pressure;z[3]=j.penetration;z[4]=j.depth;
 }
}
'''
    return src
@lru_cache(maxsize=2)
def compile_g(device):
    txt=source_g()
    names=KERNELS+['graincheck']
    if device:return dict(zip(names,gpu(txt,names)))
    lib=cpu(txt,True)
    v={k:getattr(lib,k) for k in names}
    for f in v.values():f.restype=None
    return v
class Population(Detail):
    def __init__(self,device=True):
        self.cells=tuple(KEYS);self.turns=24;self.cap=64;self.case='trunk';self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=compile_g(device)
        self.geo=shape_files(self.case,device,False);self.sync()
def proposal(kind,k,block=60,trials=4096,width=512,extra=None):
    assert 0<=k<=8 and kind in GRAIN
    params=dict(smooth=k/8.,bridge=float(4+GRAIN.index(kind)))|(extra or {})
    p=arrange('mixed','single',block,trials,ctrl=params,width=width)
    return p|dict(key=kind+'_'+str(k),grain=kind,numerator=k,source=hashlib.sha256(source_g().encode()).hexdigest())
def names_g():
    for k in [0,8,4,2,6,1,3,5,7]:
        for label in GRAIN:yield proposal(label,k)
def one_tape(sim,p,off,n):
    # Same natural donor key as the subsequent founder-transfer protocol.
    t=perf_counter();sim.track(p)
    seed=initialize(sim,p,off,n,0)
    ticks=PRE_T+[132+j for j in PRE_T]
    def take(s):
        if s.index==263:s.collect_final()
    v=Simulator.run(sim,times=ticks,finish=264,visit=take)
    h=v['qc']
    z=np.concatenate([h[...,:4],v['terminal'][None]],0).sum(2).transpose(1,0,2).astype('u2')
    assert not (np.diff((z>0).astype('i1'),axis=1)>0).any()
    x=v['snapshot'].sum(2).transpose(1,0,2)
    for i,kind in enumerate(GUILDS):
        np.testing.assert_array_equal(x[:,:,FIELDS[kind+'.n']],z[:,ticks,i])
    np.testing.assert_allclose(x[:,-1,FIELDS['focal.kg_body']],sim.last[:,0],atol=1.e-7,rtol=1.e-13)
    out=dict(natural=x,allocation=sim.last,donor=z,seed=seed,eligible=z[:,132,0]>=6,donor_final=v['terminal'].astype('u2'))
    meta=dict(total=h[...,:4].sum((0,1,2)).astype('i8').tolist(),maxerr=h[...,7:12].max((0,1,2)).tolist(),
              worlds=n,eligible=int(out['eligible'].sum()),last=int((z[:,-1,0]>0).sum()),wall=perf_counter()-t)
    return out,meta
def words_numpy(x):
    # NumPy uint64 reference for 32-bit wrapping counters. Disjoint from GPU code.
    y=x.astype(np.uint64)
    p,q,k,l,d,s,i,t=y[:,:8].T
    mask=np.uint64(2**32-1)
    def philox(a,b):
        c,e=s,d;g,h=k,l
        for j in range(10):
            u=a*np.uint64(0xd2511f53);v=c*np.uint64(0xcd9e8d57)
            a,b,c,e=(v>>32)^g^b,v&mask,(u>>32)^h^e,u&mask
            g=(g+0x9e3779b9)&mask;h=(h+0xbb67ae85)&mask
        return a,b
    w,u=philox(106+8*t,i)
    rank=np.select([p==1,p==2],[philox(np.full_like(i,606),i)[1],philox(np.full_like(i,607),0*i)[1]],default=u)
    return (w>>29).astype('i4'),np.where(p==3,x[:,1]==1.,(rank>>9)+.5<x[:,1]*8388608)
def independent(x):
    j,flag=words_numpy(x)
    z,q,k,l,d,s,i,t,b,th,sc,length,force,logmass,defense,shell=x.T
    depth=(10+18*defense)*(.72+.28*np.exp(logmass/3))
    def direct_q(count):
        return direct(np.array((b,th,sc,length,depth,0*b+4.,0*b+1.,0*b+count,j//2,j%2)).T)[:,1]
    a=direct_q(2.);b0=direct_q(3.)
    resist=(42+89*defense)*shell
    def score(v):return np.minimum(1.,37.*sc*length/depth)/(1.+(resist/v)**3.15)
    pr=np.where(flag,b0,a)
    chance=np.where(z==3,score(a)*(1-q)+q*score(b0),score(pr))
    return np.column_stack((flag,j,pr,chance,depth))
def validate():
    MIX.mkdir(exist_ok=True,parents=True)
    # Every mode and quantile, each with repeated event/individual/region keys.
    cg=Population();cc=Population(False)
    n=2**17
    u=np.random.Generator(np.random.Philox(9347629))
    a=u.random((n,16))
    a[:,0]=np.arange(n)%4;a[:,1]=(np.arange(n)//4%9)/8
    a[:,2:8]=np.floor(a[:,2:8]*[2**32,2**32,8,264,128,24])
    a[:,8:12]=np.exp(a[:,8:12]*[.5,.8,1.,.8]-[.25,.4,.51,.4])
    a[:,12]=an.F0*(a[:,8]*a[:,10])**2
    a[:,13]=4*a[:,13]-2.
    a[:,15]+=.49
    # Counterfactuals with the same landscape/predators, or only the same region.
    a[1::4,1:]=a[::4,1:];a[2::4,1:]=a[::4,1:];a[3::4,1:]=a[::4,1:]
    a[:,1]=np.repeat((np.arange(n//4)%9)/8,4)
    # Last 12,288 entries have repeated tapes across changes of t and id.
    m=12288
    v=a[-m:].reshape(-1,4,4,16)
    v[:,1:,:,:]=v[:,:1,:,:]
    v[:,1,:,7]=(v[:,1,:,7]+1)%24
    v[:,2:,:,6]=(v[:,2:,:,6]+17)%128
    v[:,3,:,7]=(v[:,3,:,7]+7)%24
    ref=independent(a);stats0=[]
    for s in (cc,cg):
        o=s.xp.empty((len(a),5));s.call('graincheck',len(a),s.xp.asarray(a),o)
        value=s.host(o);err=abs(value-ref)/np.maximum(1.,abs(ref))
        assert err.max()<2.e-12 and not err[:,:2].any(),err.max(0)
        y=value[-m:,0].reshape(-1,4,4)
        assert np.array_equal(y[:,0,1],y[:,1,1]) and np.array_equal(y[:,2,1],y[:,3,1])
        assert not np.diff(y[:,:,2],axis=1).any()
        stats0.append(dict(n=len(a),device=s.device,error=err.max(0).tolist()))
    diagnostics=[]
    for grain in range(3):
        for k in range(9):
            ok=(a[:-m,0]==grain)&(a[:-m,1]==k/8.)
            rate=np.mean(value[:-m][ok,0]);assert abs(rate-k/8.)<.038
            diagnostics.append(dict(grain=GRAIN[grain],q=k/8,observed=rate,n=ok.sum()))
    dump(MIX/'switch.csv',diagnostics)
    print('arithmetic',stats0,flush=True)
    checks=[]
    for k in range(9):
        first=None
        if k in (8,0):
            p=arrange('mixed','single' if k==0 else 'paired',70,128)
            first,_=one_tape(Detail(True),p,0,4)
        for g in GRAIN:
            p=proposal(g,k,70,128)
            u1,h=one_tape(cg,p,0,4)
            if first is not None:compare(u1,first)
            u2,j=one_tape(cc,p,0,4)
            e=compare(u1,u2)
            assert h['total']==j['total']
            checks.append(dict(q=k/8.,grain=g,worlds=4,max_error=e,last=h['last']))
        print('endpoints',k,max(b['max_error'] for b in checks),flush=True)
    p=proposal('event',0,71,128,128,dict(spread=0.,mut=0.))
    donor,info,resident=history(cg,p,0,128)
    ok=donor['eligible'];assert ok.any(),info
    for mask in range(32):
        z,_=apply(cg,p,0,128,donor,resident,mask)
        if not mask:base=z
        for col in ['last','count','fert','expected']:
            np.testing.assert_array_equal(z[col][ok],base[col][ok])
    print('invariant',ok.sum(),flush=True)
    put(MIX/'checks.json',dict(source=p['source'],arithmetic=stats0,worlds=checks,nochange=int(ok.sum()),masks=32))
if __name__=='__main__':validate()
