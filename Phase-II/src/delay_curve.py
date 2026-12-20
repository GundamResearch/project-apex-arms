"""CB3. Restore all individual votes and exact occupation thresholds for altered direct delay costs."""
from value_parts import *
from value_score import UNIT
from scipy.stats import t
GRID=np.linspace(0.,4.,401)
REP=4096
KEYBOOT=79030661
def baseline(code,n0=None):
    meta=book(code);sig=sha(CB/code/'design.json')
    candidates=[]
    for off in range(0,n0 or 2*meta['n'],N):
        f=where(code,off)
        assert available(f,sig)
        with np.load(f) as x:
            q=x['control_reports'].reshape(3,3,N,6,-1)
            rate=q[:,0,:,:,31]
            charge=q[:,0,:,:,32]-q[:,2,:,:,32]
            assert charge.min()>=0.
            v=x['control_votes'].reshape(3,3,N)
            expected=x['control_expected'].reshape(3,3,N)
            route=x['route']
            valid=x['valid']
            np.testing.assert_array_equal(count(rate,charge,1.),v[:,0])
            for j in range(3):
                pred,g=to_recruits(v[:,j],route)
                np.testing.assert_array_equal(pred/131072.,expected[:,j])
            candidates.append((rate.copy(),charge.copy(),expected[:,2].copy(),route,valid))
    return tuple(np.concatenate(a,axis=ax) for a,ax in zip(zip(*candidates),(1,1,1,0,0)))
def count(rate,charge,b):
    vals=rate*np.exp((1.-b)*charge)
    return np.floor(np.clip(vals,0.,128.)*16384.+.5).sum(-1).astype('u4')
def contrast(data,b):
    rate,charge,ctrl,route,live=data
    votes=count(rate,charge,b)
    n,g=to_recruits(votes,route)
    row=(n/131072.-ctrl).reshape(3,-1,2).mean(-1)
    assert np.all(row[:,~live[::2]]==0.)
    return row[:,live[::2]]
def validate(code='exchange'):
    s=Expression();data,m,stored=prepare_key(s,code,0)
    with np.load(where(code,0)) as x:
        for k,u in compact_inputs(data).items():np.testing.assert_array_equal(u,x[k])
    rate,charge,ctrl,route,live=baseline(code,N)
    col=PARAM.index('neuraldelay')
    original=s.params[s.w:,col].copy()
    assert s.host(original).min()>0.
    rows=[]
    for b in [0.,.125,.5,1.,1.25,2.,4.]:
        s.params[s.w:,col]=original*b
        votes=count(rate,charge,b)
        e,g=to_recruits(votes,route)
        for i,mask in enumerate([-1,0,FULL]):
            z,rec,expect=ref_one(s,data,mask,'whole')
            np.testing.assert_array_equal(z,votes[i])
            np.testing.assert_array_equal(e[i]/131072.,expect)
            diff=abs(rec[...,31]-rate[i]*np.exp((1.-b)*charge[i])).max()
            assert diff<1.e-12
            rows.append(dict(price=b,layer=LEVELS[i],weight_error=diff,n=len(z),gap=g))
    print('recreated',len(rows)*N,'votes and recruitment counts. Largest per-agent rate error',max(x['weight_error'] for x in rows))
    put(CB/code/'repricing_audit.json',dict(rows=rows))
def first(y):
    k=np.argmax(y<=0.,axis=-1)
    return np.where(y[...,-1]>0.,len(GRID),k)
def summarize(code='exchange',n0=None,save=True):
    data=baseline(code,n0);live=data[-1][::2]
    n=live.sum()
    vals=np.stack([contrast(data,b) for b in GRID],axis=-1)
    assert (np.diff(vals,axis=-1)<=0).all()
    point=vals.mean(1)
    s=vals.std(1,ddof=1)/np.sqrt(n)
    rng=np.random.Generator(np.random.Philox(KEYBOOT))
    W=rng.multinomial(n,np.full(n,1./n),size=REP).astype('d')/n
    # Same bootstrap pair weights across all 3 origins and 401 prices.
    replicates=np.stack([W@z for z in vals])
    maxdev=abs(replicates-point[:,None]).max((0,2))
    half=float(np.quantile(maxdev,.95,method='higher'))
    flags=first(replicates)
    paths=[];status=[]
    for j,name in enumerate(LEVELS):
        def pair(k):
            if k>=len(GRID):return GRID[-1],np.inf
            if k==0:return -np.inf,0.
            return GRID[k-1],GRID[k]
        for i,b in enumerate(GRID):
            paths.append(dict(code=code,origin=name,n=n,multiplier=b,mean=point[j,i],se=s[j,i],sim_low=point[j,i]-half,
                              sim_high=point[j,i]+half,positive=int((vals[j,:,i]>0).sum()),negative=int((vals[j,:,i]<0).sum())))
        k=int(first(point[j]))
        lo,hi=pair(k)
        if 0<k<len(GRID):
            for it in range(18):
                mid=(lo+hi)*.5
                if contrast(data,mid)[j].mean()>0.:lo=mid
                else:hi=mid
        low=pair(int(first(point[j]-half)))[0];high=pair(int(first(point[j]+half)))[1]
        per=np.quantile(flags[j],[.025,.975],method='nearest')
        status.append(dict(code=code,origin=name,eligible=n,requested=len(live),reps=REP,seed=KEYBOOT,
            free=point[j,0],half=point[j,50],nominal=point[j,100],double=point[j,200],left=lo,right=hi,
            bootstrap_low=pair(int(per[0]))[0],bootstrap_high=pair(int(per[1]))[1],sim_low=low,sim_high=high,sim_halfwidth=half))
    a=pd.DataFrame(status);print(a.round(6).to_string(index=False))
    if save:
        assert n0 is None
        pd.DataFrame(paths).to_csv(CB/code/'delay.csv',index=False)
        a.to_csv(CB/code/'breakpoint.csv',index=False)
    return a
if __name__=='__main__':
    if 'audit' in sys.argv:validate()
    else:
        for code in sys.argv[1:] or CB_JOBS:summarize(code)
