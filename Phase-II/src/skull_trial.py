"""CS3. Paired introductions with a separate internal transfer and a natural continuation."""
from cranial import *
from time import perf_counter
from itertools import product,permutations
TRIALS=2048
CSKEY=1533926623
CS_DRAW=722039822
TREATMENT=tuple([0,31]+[1<<j for j in range(5)]+[31^(1<<j) for j in range(5)]+[i for i in range(1,31) if bin(i).count('1') in (2,3)])
assert sorted(TREATMENT)==list(range(32))
def arrange(law,mode,block=0,trials=TRIALS,ctrl=None,masks=TREATMENT,width=512):
    seed=CSKEY+block*100000
    return dict(law=law,mode=mode,block=block,draw=CS_DRAW,seed=seed,pre_add=[10000,20000,0],positions=6,cells=list(KEYS),
        trials=trials,width=width,masks=list(masks),calendar=[0,132,264],groups=HEAD_GROUP,genes=AG,
        treatments=FOOD['thin']|INFO['stable']|dict(account=1.)|settings_h(law,mode)|(ctrl or {}),
        fields=COLUMNS_CQ,pre=PRE_T,post=POST_T,source=hashlib.sha256(source_h().encode()).hexdigest())
def hasher(g):
    return hashlib.sha256(np.ascontiguousarray(g).view('u1')).hexdigest()
def initialize(s,p,off,n,tape):
    base=p['seed']+p['pre_add'][tape]
    worlds=[spec(seed=base+off+k,start='plains',controls=p['treatments'],prey=True,competitor='evolving') for k in range(n)]
    s.allocate(worlds);s.span=(0,264)
    return base+off+np.arange(n)
def pick(p,off,last):
    raw={'start':p['seed'],'draw':p['draw']}
    ix=np.full((len(last),p['positions']),-1,'i4')
    for j,v in enumerate(last):
        choose=draw(raw,off+j,v,p['positions'])
        if choose is not None:
            ix[j]=choose
            assert len(set(choose))==p['positions']
    return ix
def begin(s,p,off,n):
    t=perf_counter()
    tape=[initialize(s,p,off,n,0)]
    c=s.cap;size=p['positions'];assert c==64 and len(KEYS)==8
    y,a=summary(s,0,True)
    ages=s.host(s.pool[:,:c]).reshape(n,-1,26)
    eligible=y['last'][:,:,0].sum(1)>=size
    index=pick(p,off,y['last'][:,:,0])
    assert np.array_equal(index[:,0]>=0,eligible)
    found=ages[np.arange(n)[:,None],index].copy()
    found[~eligible]=0
    carrier=hasher(s.host(s.pool))
    z,b=summary(s,132,True)
    assert np.array_equal(y['last'].sum(1),z['count'][:,0])
    first=perf_counter()
    tape.append(initialize(s,p,off,n,1))
    r,h=summary(s,0,True)
    residents=(s.pop[:,:,1:].copy(),s.pool[:,c:].copy())
    assert np.array_equal(s.host(residents[0]),r['last'][:,:,1:])
    rest=hasher(s.host(residents[1]))
    tape.append(initialize(s,p,off,n,2))
    s.pop[:,0,0]=size
    s.call('start_life',s.z*6*c,s.recipe,s.pop,s.seeds,s.params,s.pool)
    naive=s.host(s.pool[::s.d,:size])
    assert not s.xp.any(s.pool[::s.d,size:c])
    data=dict(eligible=eligible,slots=index,stock=found,naive=naive,seed=np.stack(tape),
        resident_counts=r['last'],donor_counts=y['last'],donor_final=z['last'],
        donor=np.concatenate([y['count'][:,:132],z['count']],axis=1),resident=r['count'],
        traits=np.concatenate([y['traits'],z['traits']],axis=1),geography=np.concatenate([y['geography'],z['geography']],axis=1))
    ledger=dict(total=(np.array(a['total'])+b['total']+h['total']).tolist(),
            maxerr=np.maximum.reduce([a['maxerr'],b['maxerr'],h['maxerr']]).tolist(),
            pulses=3*n,eligible=int(eligible.sum()),source=carrier,residents=rest,naive=hasher(naive),stock=hasher(found),
            wall=perf_counter()-t,donor_wall=first-t)
    return data,ledger,residents
def hybrid(d,mask):
    g=d['naive'].copy()
    for i,cols in enumerate(HEAD_GROUP.values()):
        if (mask>>i)&1:g[:,:,cols]=d['stock'][:,:,cols]
    if mask:g[~d['eligible']]=0.
    return g
def apply(s,p,off,n,d,residents,mask):
    t=perf_counter()
    seed=initialize(s,p,off,n,2)
    assert np.array_equal(seed,d['seed'][2])
    c=s.cap;size=p['positions'];s.pop[:,0,0]=0
    s.pool[:,:c]=0.
    s.pop[:,:,1:]=residents[0];s.pool[:,c:]=residents[1]
    use=d['eligible'] if mask else np.ones(n,bool)
    s.pop[:,0,0]=s.xp.asarray(use.astype('u4'))*size
    g=hybrid(d,mask)
    s.pool[::s.d,:size]=s.xp.asarray(g)
    s.index=132
    v,m=summary(s,132,False)
    np.testing.assert_array_equal(v['count'][:,0,1:],d['resident_counts'][:,:,1:].sum(1))
    np.testing.assert_array_equal(v['count'][:,0,0],size*use)
    if mask:assert not v['count'][~use,:,0].any() and not v['expected'][~use].any()
    if mask not in (0,31):
        v['traits']=v['traits'][:,[0,-1],:30]
        del v['geography']
    v['seed']=seed
    return v,m|dict(pulses=n,stock=hasher(g),wall=perf_counter()-t)
def compare(x,y):
    assert set(x)==set(y)
    err=0.
    for k,t in x.items():
        if t.dtype.kind!='f' or k in ('stock','naive','path','expected','fert'):
            np.testing.assert_array_equal(t,y[k],err_msg=k)
        else:err=max(err,float(np.max(abs(t-y[k])/np.maximum(1.,abs(t)))))
    assert err<1.e-10
    return err
def validate():
    out=[];t=perf_counter();a=Skull(True);b=Skull(False)
    for j,(l,m,extra) in enumerate([('square','median',{}),('affine','paired',{}),('mixed','single',{}),
         ('linear','median',{}),('cube','paired',{'gait':0.,'action':0.}),
         ('blind','single',{'niche':44940./an.F0}),('square','paired',{'spread':0.,'mut':0.})]):
        k=(0,31,1,29,13,7) if j<6 else range(32)
        p=arrange(l,m,41+j,ctrl=extra)
        n=8 if j!=6 else 6
        errors=[];device=[];eligible=[]
        for s in [a,b]+([Expression(device=True)] if j==0 else []):
            d,h,states=begin(s,p,0,n)
            eligible.append(h['eligible'])
            if not device:device=[d]
            else:errors.append(compare(d,device[0]))
            result=[]
            for mask in k:
                v,w=apply(s,p,0,n,d,states,mask)
                if mask==0:z=v
                if j==6:
                    for key in ('count','last','expected','fert'):
                        good=d['eligible']
                        np.testing.assert_array_equal(v[key][good],z[key][good])
                result.append(v)
            if s is a:device+=result
            else:
                errors.extend(compare(x,y) for x,y in zip(result,device[1:]))
                if s is not b:
                    assert max(compare(x,y) for x,y in zip(result,device[1:]))==0
                    assert compare(device[0],d)==0
            del states
        assert min(eligible)==max(eligible)
        rec=dict(law=l,site=m,controls=extra,keys=n,eligible=eligible[0],cases=len(k),
                pulses=(3+len(k))*n,err=max(errors),seconds=perf_counter()-t)
        print(rec,flush=True);out.append(rec)
    put(WIDE/'replay.json',dict(checks=out,seconds=perf_counter()-t))
if __name__=='__main__':validate()