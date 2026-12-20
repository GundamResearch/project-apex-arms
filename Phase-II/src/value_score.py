"""CB1. Paired full subset awards, equivalent integer and Walsh formulae, two-level comparator."""
from value_parts import *
from portable_score import order_coeff
from math import lcm
from scipy.stats import t
import sys
D=len(PARTS);K=FULL+1;UNIT=262144
def loadcode(code,limit=None):
    f=CB/code/'design.json';cfg=get(f);assert cfg==book(code)
    sig=sha(f);n2=cfg['n']*2 if limit is None else limit
    assert n2%N==0 and n2<=cfg['n']*2
    y=np.zeros((3,K,n2//2),'i4')
    use=np.zeros(n2//2,'?')
    age=[];records=[];seconds=0.;gap=1.;nominal=0
    for off in range(0,n2,N):
        sel=slice(off//2,(off+N)//2)
        q=where(code,off)
        assert available(q,sig)
        meta=get(q.with_suffix('.json'))
        assert meta['key']==VAULT+1000000*cfg['block']+100000+off
        assert meta['seed']==meta['key']-100000
        age.append(meta)
        with np.load(q) as z:
            route=z['route'];control=z['control_expected'];valid=z['valid']
            assert digest(z['naive'])==meta['naive'] and digest(z['stock'])==meta['initial']
            np.testing.assert_array_equal(z['external'],z['stock'][np.arange(N)^1])
            counts=z['control_census'][:,:,0].sum(1)
            np.testing.assert_array_equal(valid,(counts>=6)&(counts[np.arange(N)^1]>=6))
            use[sel]=valid[::2]
        for start in range(0,K,TAKE):
            t0=where(code,off,start);assert available(t0,sig)
            item=get(t0.with_suffix('.json'))
            assert item['off']==off and item['start']==start and item['n']==N*TAKE*3
            records.append(item)
            with np.load(t0) as z:w=z['votes']
            assert w.shape==(3,TAKE,N) and not w[:,:,~valid].any()
            for j in range(3):
                u,d=to_recruits(w[j],route)
                gap=min(gap,d)
                y[j,start:start+TAKE,sel]=u[:,::2]+u[:,1::2]
        for j,mask in enumerate((0,FULL)):
            np.testing.assert_array_equal(y[:,mask,sel]/UNIT,control[3+3*j:6+3*j].reshape(3,-1,2).mean(2))
    data=dict(pairs=n2//2,worlds=n2,eligible=int(use.sum()),masks=K,policies=3,minimum_rounding_gap=gap,
        first_worlds=sum(m['n'] for m in records),agents=sum(m['agents'] for m in records),
        trials=sum(m['decisions'] for m in records),steps=132*n2,pre_agents=np.sum([a['breeders'] for a in age],0).astype('i8').tolist(),
        first_seconds=sum(m['seconds'] for m in records),prior_seconds=sum(a['seconds'] for a in age),
        maximum_error=max(a['err'] for a in age))
    return y,use,data
@lru_cache(maxsize=1)
def weights():
    weights=factorial_weights(D)
    den=lcm(*[D*comb(D-1,i) for i in range(D)])
    w=np.rint(weights*den).astype('i8')
    assert (w.sum(1)==0).all() and (abs(w).sum(1)==2*den).all()
    assert abs(w/den-weights).max()<1.e-16
    ids=np.arange(K)
    order=np.array([int(i).bit_count() for i in ids])
    on=(ids[None,:] & (1<<np.arange(D)[:,None]))>0
    A=order_coeff()
    return w.astype('d'),den,on,order,np.asarray(A[0]),A[2]
def walsh(y):
    z=y.copy()
    m=1
    while m<len(z):
        u=z.reshape(-1,m*2)
        a=u[:,:m].copy();b=u[:,m:].copy()
        u[:,:m]=(a+b)/2;u[:,m:]=(b-a)/2
        m*=2
    return z
def integer_contribution(w,x,den):
    # IEEE double is exact for these bounded integer inputs, products, sums and differences.
    assert np.max(abs(w).sum(1)).item()*int(abs(x).max())<2**52
    ans=w@x.astype('d')
    assert np.array_equal(ans,np.rint(ans))
    np.testing.assert_array_equal(ans.sum(0),(x[-1].astype('i8')-x[0])*den)
    return ans/den/UNIT
def evaluate(code,limit=None,save=True):
    raw,ok,m=loadcode(code,limit)
    assert not save or limit is None
    w,den,on,order,idx,owen=weights();labels=list(PARTS)
    scores=[];interactions=[];levels=[];energy=[];effects=[]
    parties={};compare={};subset=[]
    worst=0.;check=0.;vmax=0.
    for name,x in [(p,raw[j]) for j,p in enumerate(LAYERS)]+[(a,raw[b]-raw[c]) for a,b,c in PAIRS]:
        vals=x[:,ok].mean(1)/UNIT
        specific=vals[-1]-vals[0]
        z=integer_contribution(w,x,den)
        alt=owen@x[idx].astype('d')/UNIT
        exact=z[:,ok].mean(1);mid=alt[:,ok].mean(1)
        # For f defined on ±1, all odd Walsh terms contribute 2/|S| to each member.
        b=walsh(vals)
        u=(order%2)>0
        v=on[:,u].astype('d')@(2.*b[u]/order[u])
        eq=max(abs(v-exact).max(),abs(mid.sum()-specific),abs(b[0]-vals.mean()),abs(b.sum()-vals[-1]))
        worst=max(worst,float(eq))
        assert eq<1.e-10
        parties[name]=z;compare[name]=vals
        levels.append(dict(code=code,channel=name,naive=vals[0],foreign=vals[-1],gap=specific,lowest=vals.min(),
            highest=vals.max(),positive=int((vals>0).sum()),negative=int((vals<0).sum()),equal=int((vals==0.).sum())))
        for k in range(1,D+1):
            energy.append(dict(code=code,channel=name,degree=k,terms=int((order==k).sum()),
                   variance=float(np.sum(b[order==k]**2)),total=float(np.var(vals))))
        assert abs(sum(b[1:]**2)-np.var(vals))<1.e-10
        for i,part in enumerate(labels):
            mask=1<<i
            for denom,active in [('eligible',ok),('attempted',np.ones_like(ok))]:
                y=z[i,active]
                mu=linear(y,42)
                levels0=dict(code=code,channel=name,part=part,denominator=denom)
                scores.append(levels0|mu|dict(owen=alt[i,active].mean(),
                    alone=(x[mask,active]-x[0,active]).mean()/UNIT,last=(x[-1,active]-x[FULL-mask,active]).mean()/UNIT,
                    positive=int((y>0.).sum()),negative=int((y<0.).sum())))
            if name in ['net','use','payment']:
                h=np.where(~on[i])[0]
                delta=vals[h+mask]-vals[h]
                subset.append(dict(code=code,channel=name,part=part,min_change=delta.min(),max_change=delta.max(),
                      beneficial=int((delta>0.).sum()),damaging=int((delta<0.).sum()),contexts=len(delta)))
            for j in range(i):
                h=np.where(~(on[i]|on[j]))[0]
                u=1<<j
                dif=vals[h+mask+u]-vals[h+mask]-vals[h+u]+vals[h]
                mean=np.bincount(order[h],weights=dif)/np.bincount(order[h])
                # Independent formula on uniformly weighted coalition sizes.
                ks=(on[i]&on[j]&(order%2==0))
                group=4.*sum(b[ks]/(order[ks]-1))
                check=max(check,abs(group-mean.mean()))
                interactions.append(dict(code=code,channel=name,i=part,j=labels[j],effect=mean.mean(),
                      earliest=dif[0],latest=dif[-1]))
    assert check<1.e-10
    close=abs(parties['net']-parties['use']-parties['payment']).max()
    assert close<1.e-11
    summary=m|dict(lcm_denominator=den,walsh_error=worst,second_difference_error=float(check),additive_error=float(close))
    df=pd.DataFrame(scores)
    if save:
        dest=CB/code
        for k,v in [('shapley',scores),('effects',levels),('pairs',interactions),('order',energy),('contexts',subset)]:
            pd.DataFrame(v).to_csv(dest/(k+'.csv'),index=False)
        pd.DataFrame({'mask':np.arange(K),'order':order,**compare}).to_csv(dest/'map.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
        put(dest/'audit.json',summary)
    print(code,summary,flush=True)
    print(df[(df.channel=='net')&(df.denominator=='eligible')][['part','estimate','low','high','owen','alone','last']].round(6).to_string(index=False),flush=True)
    print(pd.DataFrame(levels).round(6).to_string(index=False),flush=True)
    return df
if __name__=='__main__':
    for code in sys.argv[1:] or CB_JOBS:
        partial(code);evaluate(code)
