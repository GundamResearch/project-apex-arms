"""CF1. A task-specific intervention with free inheritance, costs, and exposure."""
from interference_panel import *
from motor_audit import synthetic
from functools import lru_cache
CF=BH/'orientation'
TRIALS=['F0','F1','R0','R1','M1']
MODEL_CF=['reserve','transfer']
def axis_code(t,c,d):
    raw=cc_text(t,c,d)
    i=raw.index('INLINE Hold affordable')
    raw=raw[:i]+'''INLINE int read_orientation(int i,const R *p){
        return p[0]>r(1.5)?(825+i%165):i;
    }
'''+raw[i:]
    for a,b in [('Hold q=affordable(b,i,','Hold q=affordable(b,read_orientation(i,cfg),'),
                ('Hold h=affordable(b,k,','Hold h=affordable(b,read_orientation(k,p),')]:
        assert raw.count(a)==1
        raw=raw.replace(a,b)
    return raw
@lru_cache(maxsize=2)
def axis_kernels(dev):
    raw=axis_code(24,64,8)
    names=KERNELS+['allele_probability','transmission','handling_stats','review_handling','cc_toggle']
    if dev:return dict(zip(names,gpu(raw,names)))
    lib=cpu(raw,True)
    funcs={k:getattr(lib,k) for k in names}
    for f in funcs.values():f.restype=None
    return funcs
class Direction(Interference):
    def __init__(self,dev=True):
        super().__init__(dev)
        self.kernels=axis_kernels(dev)
def axis_recipe(regime,rom,code,block,state):
    assert regime in MODEL_CF and state in TRIALS
    opts=dict(threat=.60,rival_axis=0.,dividend=0.) if regime=='reserve' else {}
    h=conditions_cc(rom,'fixed60' if code==4 else 'mix40_90',block,load_code=code,
           sd_axis=0. if state[0]=='F' else 1.,opportunity=(2. if state=='M1' else 1.),**opts)
    return h
def invoke(s,h,state,n,k):
    a='enabled' if state[-1]=='1' else 'blocked'
    x,m=one_job(s,h,n,k,'whole',a)
    validate_cc(h,x,m,k,n)
    settings=s.host(s.settings)
    assert np.all(settings[:n,0]==1.)
    assert np.all(settings[n:,0]==(0. if a=='blocked' else h['opportunity']))
    assert (settings[:,8]==.003).all()
    if state[0]=='F':
        assert abs(x['start'][:,27]).max()==0. and not x['contributions'][:,27].any()
    return x,m
def compare(a,b,exact):
    worst=0.;total=0
    for key in a:
        x=a[key];y=b[key]
        assert x.shape==y.shape
        if exact or key in ['terminal','first']:np.testing.assert_array_equal(x,y,err_msg=key)
        else:np.testing.assert_allclose(x,y,rtol=1.e-8,atol=1.e-8,err_msg=key)
        diff=abs(x.astype('d')-y)/np.maximum(1.,abs(x.astype('d')))
        if np.isfinite(diff).any():worst=max(worst,float(np.nanmax(diff)))
        total+=x.size
    return total,worst
def validate():
    CF.mkdir(exist_ok=True)
    t=perf_counter();rng=78761
    dev=Direction(True);host=Direction(False);old=Motor(False);cc=Interference(False)
    g,p,v=synthetic(120000,rng)
    p[:,0]=2.
    r=dev.probe(g,p,v);y=host.probe(g,p,v)
    np.testing.assert_allclose(r,y,rtol=1.e-10,atol=1.e-10)
    p[:,0]=1.
    free=cc.probe(g,p,v)
    g[:,27]=0.;masked=cc.probe(g,p,v)
    np.testing.assert_array_equal(y[:,:11],free[:,:11])
    np.testing.assert_allclose(y[:,11:],masked[:,11:],rtol=1.e-12,atol=1.e-12)
    changed=(free[:,12]!=y[:,12]).sum()
    assert changed>10
    print('masked',int(changed),'of',len(y),flush=True)
    stat=[];num=0;n=4
    for regime in MODEL_CF:
        for state in TRIALS:
            h=axis_recipe(regime,1.75,-1,253,state)
            x,m=invoke(host,h,state,n,51000)
            v,b=invoke(dev,h,state,n,51000)
            shifts,err=compare(x,v,False)
            num+=n*2
            equal=None
            if state!='M1':
                a='enabled' if state[-1]=='1' else 'blocked'
                if regime=='reserve':r,_=run_one(old,h,n,51000,a)
                else:r,_=one_job(cc,h,n,51000,'whole',a)
                num+=n
                equal=compare(r,x,True)[0]
            stat.append(dict(regime=regime,state=state,terms=shifts,maximum=err,original_terms=equal))
            print(stat[-1],flush=True)
        for update in [{'sd_axis':0.},{'threat':0.,'dividend':0.}]:
            h=axis_recipe(regime,1.5,4,253,'M1')|update
            x,_=invoke(host,h,'M1',n,51011)
            v,_=invoke(host,h|dict(opportunity=1.),'R1',n,51011)
            num+=2*n
            compare(x,v,True)
    put(CF/'test.json',dict(actors=len(g),rng=rng,changed=int(changed),worlds=num,update=264,checks=stat,elapsed=perf_counter()-t))
    print('success',num,perf_counter()-t,flush=True)
if __name__=='__main__':validate()
