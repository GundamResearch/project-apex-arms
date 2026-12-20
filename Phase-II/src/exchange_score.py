"""CQ2. Keep each double-tape block intact when computing uncertainty."""
from exchange_panel import *
from scipy.stats import t as student
from io_apex import readcsv
from collections import Counter
from itertools import chain
TESTS=('match_future','match_community','future_by_community','novel_vs_naive')
MEAS=('expected','present','abundance')
SUP=MEAS+('final','early','first_meat','first_need','first_fitness','rival','grazer','browser')
def endpoints(x,size):
    n=x['count'];assert n.shape[1:]==(133,4)
    assert (n.sum(1)>=0).all() and (np.diff((n>0).astype('i1'),axis=1)<=0).all()
    assert np.array_equal(n[:,-1],x['last'].sum(1))
    assert np.array_equal(n[:,POST_T,0],x['geography'].sum(2))
    val=lambda lab:x['traits'][:,0,COLUMNS_CQ.index('focal.'+lab)]/size
    available=x['fert'][:,None].astype('f8')/16384*x['path']
    e=-np.expm1(-available/64.)
    rhs=np.ceil((2.**23*e)-.5).sum(1)/(2.**17)
    assert np.array_equal(x['expected'],rhs)
    arr=np.column_stack([rhs,n[:,-1,0]>0,n[:,:-1,0].mean(1)/512.,n[:,-1,0],n[:,8,0]>0,
        val('fresh')+val('shared'),val('ratio'),val('fitness'),n[:,-1,1:]])
    assert (arr>=0.).all()
    return arr
def contrast(x):
    # D,R,F followed by pair, direction, measurement. Average only after differencing.
    a=x[:2]
    same_future=(a[0,:,0]-a[1,:,0]+a[1,:,1]-a[0,:,1])*.5
    same_res=(a[0,0]-a[1,0]+a[1,1]-a[0,1])*.5
    novel=.5*(a[1,:,0]+a[0,:,1])-x[2].mean(1)
    return [same_future.mean(0),same_res.mean(0),same_future[1]-same_future[0],novel.mean(0)]
def independent():
    # Alternate calculation from nominal outcome codes, independent of array indexing.
    W=np.zeros((4,3,2,2))
    for i,j,k in product(range(3),range(2),range(2)):
        if i<2:
            W[0,i,j,k]=(1 if i==k else -1)/4.
            W[1,i,j,k]=(1 if i==j else -1)/4.
            W[2,i,j,k]=W[0,i,j,k]*(2 if j==1 else -2)
            W[3,i,j,k]=0. if i==k else .25
        else:W[3,i,j,k]=-.25
    assert np.all(W.sum((1,2,3))==0)
    return W
def inference(v,s,family):
    # A simultaneous precision estimate under the paired simulation design.
    w=v[s]
    z=w.mean(1);n=len(z)
    if n<=1:return dict(n=n,estimate=None,mcse=None,low=None,high=None,family=family,positive=None,negative=None,tied=None,
                         direction_a=None,direction_b=None,host_positive=None,host_negative=None,host_none=None)
    m=z.mean();se=z.std(ddof=1)/np.sqrt(n)
    t=student.isf(.025/family,n-1)*se
    return dict(n=n,estimate=m,mcse=se,low=m-t,high=m+t,family=family,positive=int((z>0.).sum()),
         negative=int((z<0.).sum()),tied=int((z==0.).sum()),direction_a=w[:,0].mean(),direction_b=w[:,1].mean(),
         host_positive=int((w>0).sum()),host_negative=int((w<0).sum()),host_none=int((w==0).sum()))
def whole(f,d,indices,save=True,family=48):
    path=f/'plan.json'
    assert get(path)==d
    sig=sha(path);positions=d['positions']
    records=[];headers=[];totals=[];clim=[];alloc=[];source=[];outcomes=[]
    valid=[];g=[];audits=[];outb=[]
    n=d['width'];start=d['start']
    for off in indices:
        def read(j):
            file=savepath(f,off,j)
            v=restore(file,sig,off,j)
            assert v
            with np.load(file,allow_pickle=False) as z:a={k:z[k] for k in z}
            np.testing.assert_array_equal(a['seed'],np.arange(n)+start+off+(d['pre_add'] if j<0 else 0))
            return v,a
        m,prev=read(-1)
        audits+=m['before'];assert m['source_hash']==digest(prev['stock'])
        yes=prev['valid']
        e=prev['last'][:,:,:,0].sum(2)>=positions
        assert np.array_equal(e,prev['complete']) and np.array_equal(prev['count'][:,:,-1],prev['last'].sum(2))
        raw=e.reshape(2,-1,2).all((0,2))
        np.testing.assert_array_equal(yes,np.repeat(raw,2))
        assert m['kept']==int(raw.sum())
        valid.append(raw)
        donor=prev['stock']
        for a in range(2):
            for i in range(n):
                ix=draw(d,off+i,prev['last'][a,i,:,0],positions)
                if ix is None:
                    assert np.all(prev['ids'][a,i]==-1) and not donor[a,i].any()
                else:np.testing.assert_array_equal(prev['ids'][a,i],ix)
        source.append(np.stack([prev['count'][:,:,-1,0],e],axis=-1))
        g.append(donor.mean(2))
        z=np.empty((3,2,2,n,len(SUP)))
        naive=None
        for j,c in enumerate(cells()):
            i,r,k=[c[q] for q in 'DRF'];u,a=read(j)
            assert u['exposure']==c
            audits.append(u)
            if naive is None:naive=u['naive']
            assert naive==u['naive']
            b=donor[i,np.arange(n)^1].copy() if i<2 else a['naive'].copy()
            if i==2:assert digest(b)==naive
            b[~yes]=0.
            assert digest(b)==u['stock']
            np.testing.assert_array_equal(a['count'][:,0,0],yes*positions)
            np.testing.assert_array_equal(a['count'][:,0,1:],prev['last'][r,:,:,1:].sum(1))
            obs=endpoints(a,positions)
            assert not obs[~yes,:8].any()
            z[i,r,k]=obs
        outcomes.append(z)
    X=np.concatenate(outcomes,axis=3).reshape(3,2,2,-1,2,len(SUP))
    ok=np.concatenate(valid);eff=np.concatenate(source,axis=1)
    genes=np.concatenate(g,axis=1)
    C=np.asarray(contrast(X))
    assert np.max(abs(np.tensordot(independent(),X,axes=((1,2,3),(0,1,2)))-C))<1e-10
    assert not C[:,~ok,:,:8].any()
    p=len(ok)
    info=dict(panel=d['name'],attempted=p,eligible=int(ok.sum()),ready=eff[:,:,1].sum(1).astype(int).tolist(),
         formed_both={str(k):int(np.sum(eff[k,:,1].reshape(p,2).all(1))) for k in [0,1]},
         worlds=sum(a['worlds'] for a in audits),updates=sum(a['worlds']*a['duration'] for a in audits),
         adults=np.array([a['total'] for a in audits]).sum(0).astype('i8').tolist(),
         maximum=float(np.max([a['maxerr'] for a in audits])),seconds=sum(a['wall'] for a in audits),design=sig)
    info['opportunities']=sum(info['adults'][:2])*24
    assert info['worlds']==28*p and info['updates']==28*p*132 and info['maximum']<1e-9
    for j,test in enumerate(TESTS):
        for b,m in enumerate(MEAS):
            for typ,valid in [('eligible',ok),('attempts',np.ones(p,bool))]:
                q=inference(C[j,:,:,b],valid,family)
                small=(q['low']>-.025 and q['high']<.025) if m=='present' and q['n']>1 else ''
                records.append(dict(panel=d['name'],test=test,measure=m,denominator=typ,small=small,**q))
    for v in cells():
        i,r,k=[v[q] for q in 'DRF']
        for typ,valid in [('eligible',ok),('attempts',np.ones(p,bool))]:
            z=X[i,r,k][valid].reshape(-1,len(SUP))
            vals={s:float(y) for s,y in zip(SUP,z.mean(0))} if len(z) else {s:None for s in SUP}
            totals.append(dict(panel=d['name'],**v,denominator=typ,hosts=len(z),retained=int(z[:,1].sum()),**vals))
    for j,key in enumerate(AG):
        av=genes[:,:,j].reshape(2,p,2).mean(2)
        a,b=av[:,ok]
        alloc.append(dict(panel=d['name'],gene=key,n=len(a),level0=a.mean() if len(a) else '',level1=b.mean() if len(b) else '',
                       difference=(b-a).mean() if len(a) else '',se=(b-a).std(ddof=1)/np.sqrt(len(a)) if len(a)>1 else ''))
    if save:
        assert p==d['attempts']
        dump(f/'contrasts.csv',records);dump(f/'choices.csv',totals);dump(f/'genotype.csv',alloc)
        put(f/'effort.json',info)
        np.savez_compressed(f/'blocks.npz',response=X,contrasts=C,columns=np.array(SUP),eligible=ok,parents=eff,samples=genes)
    return pd.DataFrame(records),pd.DataFrame(totals),info
def assess(entries,key='main',family=48):
    summaries=[];cases=[];counts=[]
    for name,d in entries:
        a,b,h=whole(CQ/key/name,d,range(0,2*d['attempts'],d['width']),True,family)
        summaries.append(a);cases.append(b);counts.append(h)
        print(h,flush=True)
    p=pd.concat(summaries,ignore_index=True)
    p.to_csv(CQ/key/'contrasts.csv',index=False)
    pd.concat(cases,ignore_index=True).to_csv(CQ/key/'choices.csv',index=False)
    put(CQ/key/'effort.json',counts)
    print(p[(p.denominator=='eligible')&(p.measure=='present')][['panel','test','n','estimate','low','high','small']].round(5).to_string(index=False))
if __name__=='__main__':assess(list(experiments()))
