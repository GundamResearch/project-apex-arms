"""CD1. Verify every update on a small enumerated system, then the full ledger."""
from founder_flow import *
from itertools import product
from fractions import Fraction as F
from collections import defaultdict
def enumerate_cd(c,link,w,t,mode):
    # Deliberately expand the finite genealogy instead of making a matrix.
    labels=lambda n:[j*64+i for j,x in enumerate(n) for i in range(x)]
    start=labels(c[0])
    freq={tuple(start):F(1)}
    sizes=[]
    for m in range(t):
        slots=labels(c[m+1]);previous=labels(c[m]);node=[]
        for i in slots:
            a,b,h=link[m,i]
            if mode=='pedigree':opts=[(previous.index(k),F(1,2)) for k in (a,b)]
            else:
                keys=[j for j in previous if j//64==a//64]
                opts=[(previous.index(k),F(1,len(keys)) if mode=='uniform' else F(w[m,k])) for k in keys]
            assert sum(r[1] for r in opts)==1
            node.append(opts)
        fresh=defaultdict(F)
        for x in product(*node):
            factor=F(1)
            for i,p in x:factor*=p
            for prev,value in freq.items():fresh[tuple(prev[q] for q,p in x)]+=value*factor
        freq=fresh;sizes.append(len(fresh));assert sum(freq.values())==1
    def same(g):return F(sum(v==x for v in g for x in g),len(g)**2)
    return sum(same(g)*p for g,p in freq.items()),sizes
def small():
    out={}
    c=np.array([[2,2],[2,2],[0,2],[3,1]],'u4')
    c=np.pad(c,((0,0),(0,6)))
    link=np.zeros((3,512,3),'u4');w=np.zeros((3,512));found=np.zeros((512,28))
    link[0,[0,1,64,65],:2]=[[0,0],[64,65],[1,0],[65,65]]
    link[1,[64,65],:2]=[[1,0],[64,65]]
    link[2,[0,1,2,64],:2]=[[64,65],[65,64],[64,64],[65,65]]
    keys=np.random.Generator(np.random.Philox(51102609))
    link[...,2]=keys.integers(0,2**32,size=(3,512),dtype='u4')
    w[0,[0,1,64,65]]=[.75,.25,.125,.875]
    w[1,[0,1,64,65]]=[.5,.5,.75,.25]
    w[2,[64,65]]=[.875,.125]
    found[:]=keys.normal(size=found.shape)
    meta,z,spare=trace_one(c,link,w,found,222,np.arange(4,dtype='i4'),True)
    err=0.
    ix=np.arange(512);loci=np.arange(28)
    ids=np.repeat(ix[:,None],28,1)
    trial=ids.copy()
    fam=[set([j]) for j in ix]
    for t in range(4):
        at=np.flatnonzero((np.arange(64)<c[t,:,None]).ravel());q={}
        if t>0:
            selected=link[t-1]
            get=lambda a:selected[at[:,None],1-((a[at,None]>>loci)&1)]
            trial=trial.copy();trial[at]=trial[get(spare[t-1]),loci]
            ids=ids.copy();ids[at]=ids[get(selected[:,2]),loci]
            fam=[fam[i]|fam[j] for i,j,_ in selected]
        for i,how in enumerate(['uniform','weighted','pedigree']):
            r,sizes=enumerate_cd(c,link,w,t,how)
            q[how]=[str(r),sizes];err=max(err,abs(float(r)-meta[t,i+1]))
        out[str(t)]=q
        a,b=ids[at],trial[at]
        origins=lambda u:np.array([len(set(k)) for k in u.T])
        np.testing.assert_allclose(z[t,:,0],np.mean(a[:,None,:]==a[None,:,:],axis=(0,1)),atol=1.e-14)
        np.testing.assert_array_equal(z[t,:,1],origins(a))
        np.testing.assert_allclose(z[t,:,2],np.mean(found[a,loci],0),atol=1.e-14)
        np.testing.assert_allclose(z[t,:,3],np.mean(b[:,None,:]==b[None,:,:],axis=(0,1)),atol=1.e-14)
        np.testing.assert_array_equal(z[t,:,4],origins(b))
        expect=[len(set.union(*[fam[i] for i in at])),len(set(a.ravel())),
            np.mean([len(fam[i]) for i in at]),np.mean([len(set(v)) for v in a])]
        np.testing.assert_allclose(meta[t,5:9],expect,atol=1.e-14)
    assert err<1.e-13
    return dict(exact=out,max_error=err)
def full():
    tests=[(dict(),'whole','enabled'),(dict(guild='H0',mode='isolated'),'silent','blocked'),
        (dict(start='wide',lottery=True),'disabled','enabled'),
        (dict(drift=1.,mutation=0.,extras=dict(spread=0.)),'whole','enabled'),
        (dict(rich=.53),'whole','enabled')]
    m=0;err={};tags=0;disappear=0
    d=Descendants(False);g=Descendants(True);r=Interference(False)
    for j,(x,p,a) in enumerate(tests):
        h=conditions_cc(block=251,**x)
        t=perf_counter();u,b,s=ancestry_run(d,h,4,92000,p,a)
        v,k,z=ancestry_run(g,h,4,92000,p,a)
        pre,check=one_job(r,h,4,92000,p,a)
        for name,o in (u|b).items():
            w=(v|k)[name]
            if name in ['c','terminal','link','w']:np.testing.assert_array_equal(o,w)
            else:np.testing.assert_allclose(o,w,atol=2.e-8,rtol=1.e-10)
            delta=np.max(abs(o.astype('d')-w)/np.maximum(1.,abs(o)))
            err[name]=max(err.get(name,0.),delta)
        for name in ['terminal','trend','end','claims','market']:np.testing.assert_array_equal(b[name],pre[name])
        y,zz=history_cd(u,s['seed'],threads=2)
        y1,zz1=history_cd(v,z['seed'],threads=2)
        np.testing.assert_allclose(y,y1,atol=1.e-13)
        np.testing.assert_allclose(zz,zz1,atol=1.e-13)
        tags+=s['character_draws'];m+=s['n'];disappear+=int((y[:,-1,0]==0).sum())
        print(j,len(y),y[:,-1,0],round(perf_counter()-t,3),flush=True)
    return dict(worlds=m,passes=3,character_tags=tags,terminal_losses=disappear,max_relative=err)
if __name__=='__main__':
    t=perf_counter();a=small()
    print(a,flush=True)
    b=full();put(CD/'checked.json',dict(seconds=perf_counter()-t,small=a,large=b))
    print(b,flush=True)
