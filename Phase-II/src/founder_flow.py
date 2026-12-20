"""CD. H is the probability that a with-replacement pair has the same
founding label at a single simulated coordinate. No molecular time scale.
"""
from descent import *
SHADOW_KEY=24443276
@lru_cache(maxsize=1)
def calc_cd():
    src='\n'.join((ROOT/'src'/f).read_text(encoding='utf-8') for f in ('types.h','founder_flow.h'))
    lib=cpu(src,True)
    k=lib.founder_flow
    k.restype=ct.c_int
    return k
def trace_one(c,link,w,founders,seed,times=AGES_CD,extra=False):
    turns=len(link)
    assert c.shape==(turns+1,8) and link.shape==(turns,512,3)
    assert w.shape==(turns,512) and founders.shape==(512,28)
    assert times[0]>=0 and times[-1]<=turns and np.all(np.diff(times)>0)
    assert [v.dtype for v in (c,link,w,founders,times)]==['u4','u4','f8','f8','i4']
    assert len(SIDES)==14 and len(PER_TAG)==5
    out=np.zeros((len(times),len(SIDES)));result=np.zeros((len(times),28,len(PER_TAG)))
    e=np.random.Generator(np.random.Philox([SHADOW_KEY,int(seed)]))
    labels=e.integers(0,2**32,(turns,512),dtype='u4')
    err=calc_cd()(*[ptr(v) for v in (c,link,w,founders,labels,times)],ct.c_int(len(times)),ptr(out),ptr(result),ct.c_int(turns))
    if err:raise ValueError('bad pedigree '+str(err))
    if extra:return out,result,labels
    return out,result
def vet(b,y,z,times=AGES_CD):
    live=y[...,0]>0
    np.testing.assert_array_equal(y[...,0],b['c'][:,times].sum(-1))
    assert np.isfinite(y).all() and np.isfinite(z).all()
    assert not y[~live].any() and not z[~live].any()
    for a in [1,2,3,4,12]:
        v=y[...,a]
        assert v.max()<1.+1.e-10 and ((v*y[...,0])[live]>=.99999999).all(),a
    assert (y[...,5]>=y[...,6]).all() and (y[...,7]>=y[...,8]).all()
    assert (y[...,6]>=y[...,8]).all() and (z[...,1]<=y[...,6,None]).all()
    assert (np.diff(y[...,5],axis=1)<=0.).all() and (np.diff(y[...,6],axis=1)<=0.).all()
    for k in [1,4]:
        assert (np.diff(z[...,k],axis=1)<=0.).all()
    assert (y[...,8]<=28.).all()
    assert (np.diff(y[...,11],axis=1)[live[:,1:]]>=0.).all()
    np.testing.assert_allclose(y[...,4],z[...,0].mean(-1),atol=1.e-13)
    np.testing.assert_allclose(y[...,12],z[...,3].mean(-1),atol=1.e-13)
    if times[0]==0:
        for a in [1,2,3,4,12]:np.testing.assert_allclose(y[:,0,a],1./y[:,0,0])
def history_cd(b,key,threads=1):
    m=len(b['c'])
    calc_cd()
    def use(i):
        return trace_one(**{k:v[i] for k,v in b.items()},seed=key+i)
    if threads>1:
        with ThreadPoolExecutor(threads) as worker:z=list(worker.map(use,range(m)))
    else:z=[use(i) for i in range(m)]
    y,z=[np.stack(w) for w in zip(*z)]
    vet(b,y,z)
    return y,z
if __name__=='__main__':
    s=Descendants(False)
    b,x,meta=ancestry_run(s,conditions_cc(block=251),2,91000)
    calc_cd()
    t=perf_counter()
    y,z=history_cd(b,meta['seed'])
    print(perf_counter()-t,pd.DataFrame(y[0],columns=SIDES,index=AGES_CD).round(4).to_string())
