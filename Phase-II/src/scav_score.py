"""CB5. Summarize paired intervened requests and attention separately and in both orders."""
from scav_panel import *
from value_score import K,UNIT,loadcode,weights,integer_contribution
def pack(off,i,sig,truth=None):
    d=source(off)
    high=draws(off)
    stats=[];data=[];sensed=[];gap=1.
    for k in range(0,len(high),SPAN):
        f=path5(off,i,k);assert available(f,sig)
        m=get(f.with_suffix('.json'))
        assert m['off']==off and m['variant']==i and m['chunk']==k
        stats.append(m)
        with np.load(f) as x:
            q=x['ids'];raw=x['votes'];seen=x['seen']
        np.testing.assert_array_equal(q,high[k:k+len(q)])
        assert not raw[...,~d['valid']].any()
        assert not seen[...,~d['valid']].any()
        y,g=to_recruits(raw,d['route'])
        scores=y[...,::2]+y[...,1::2]
        data.append(scores);sensed.append(seen.reshape(len(q),3,2,N//2,2).mean(-1))
        gap=min(gap,g)
        if truth is not None:
            for j in (0,1):
                expected=truth[:,q+j*BIT,np.arange(off//2,(off+N)//2)].transpose(1,0,2)
                np.testing.assert_array_equal(expected,scores[:,:,0,j,j,:])
    return np.concatenate(data).astype('d')/UNIT,np.concatenate(sensed),stats,gap
def rank(z):
    repeat=z[1:-1].reshape((12,REPEAT)+z.shape[1:]).mean(1)
    return np.concatenate((z[:1],repeat,z[-1:]))
def paths(a):
    old=a[...,0,0,:]
    bid=a[...,0,1,:]
    look=a[...,1,0,:]
    joint=a[...,1,1,:]
    jac=joint+old-bid-look
    out=dict(both=joint-old,attention=look-old+.5*jac,request=bid-old+.5*jac)
    np.testing.assert_allclose(out['attention']+out['request'],out['both'],rtol=0.,atol=1.e-13)
    return out|dict(jac=jac,base=old,replaced=joint,first_look=look-old,first_request=bid-old)
def summarize(last=2048,write=True,test=True):
    assert last%N==0
    if write:assert last==2048 and test
    sig=sha(CASES/'plan.json')
    assert get(CASES/'plan.json')==plan()|dict(span=SPAN,runner=sha(ROOT/'src'/'scav_panel.py'))
    valid=np.concatenate([source(off)['valid'][::2] for off in range(0,last,N)])
    tr=None
    if test:
        tr,ok,info=loadcode('exchange',last)
        np.testing.assert_array_equal(ok,valid)
    samples=[];extra=[];details=[];base=[];allmeta=[];seen0=[];audit=[];low=1.
    for i,(account,attention) in enumerate(VARIANTS):
        blobs=[];visible=[]
        for off in range(0,last,N):
            v,u,h,g=pack(off,i,sig,tr if i==0 else None)
            blobs.append(v);visible.append(u);low=min(g,low)
            allmeta+=h
        y=rank(np.concatenate(blobs,-1)[...,valid])
        s=rank(np.concatenate(visible,-1)[...,valid])
        assert y.shape==(14,3,len(SUPPLY),2,2,valid.sum())
        for j,(access,sink) in enumerate(SUPPLY):
            primary=(not i and not j)
            m=9 if primary else 9*(len(VARIANTS)*len(SUPPLY)-1)
            label=dict(case=i,supply=j,account=account,encounter_cost=attention*.60,excess=access,sink=sink)
            if not j:
                for k,p in enumerate(LAYERS):
                    obs=s[:,k].mean(0)
                    seen0.append(label|dict(policy=p,before=obs[0].mean(),after=obs[1].mean())|linear(obs[1]-obs[0],18))
            for k,p in enumerate(LAYERS):
                items=paths(y[:,k,j])
                base.append(label|dict(policy=p)|{name:x.mean() for name,x in items.items()})
            for p,left,right in PAIRS:
                r=y[:,left,j]-y[:,right,j]
                v=paths(r)
                for route in ('both','attention','request'):
                    z=v[route].mean(0)
                    if attention==0. and route=='attention':assert not z.any()
                    if access==0. and route=='request':assert not z.any()
                    if attention==access==0.:assert not z.any()
                    e=dict(channel=p,route=route,negative=(z<0).sum(),positive=(z>0).sum(),primary=primary,fraction=valid.mean())
                    e|=linear(z,m)
                    samples.append(label|e)
                    if primary and route=='both' and test:
                        w,den,*_=weights()
                        truth=integer_contribution(w,tr[left]-tr[right],den)[-1,valid]
                        np.testing.assert_array_equal(v[route][0],(tr[left,BIT]-tr[right,BIT]-tr[left,0]+tr[right,0])[valid]/UNIT)
                        np.testing.assert_array_equal(v[route][-1],(tr[left,-1]-tr[right,-1]-tr[left,BIT-1]+tr[right,BIT-1])[valid]/UNIT)
                        audit.append(dict(channel=p,exact=truth.mean(),sample=z.mean())|linear(z-truth,3))
                extra.append(label|dict(channel=p)|{name:x.mean() for name,x in v.items()})
                if primary:
                    for a in range(len(v['both'])):details.append(dict(channel=p,rank=a)|{name:x[a].mean() for name,x in v.items()})
    q=dict(worlds=last,eligible=int(valid.sum()),blocks=len(allmeta),batches=sum(x['n'] for x in allmeta),
        samples=sum(x['kernels'] for x in allmeta),encounters=sum(x['encounters'] for x in allmeta),ledger_cases=sum(x['ledgers'] for x in allmeta),
        votes_double_error=max(x['error'] for x in allmeta),budget=max(x['budget'] for x in allmeta),quantization_gap=low)
    v=pd.DataFrame(samples);a=pd.DataFrame(extra)
    if write:
        put(CASES/'audit.json',q)
        for name,rows in [('effects',samples),('paths',extra),('levels',base),('ranks',details),('seen',seen0),('validation',audit)]:
            pd.DataFrame(rows).to_csv(CASES/(name+'.csv'),index=False)
    print(q,flush=True)
    print(v.loc[v.primary,['channel','route','estimate','low','high','negative','positive']].round(6).to_string(index=False))
    print(a.loc[(a.sink==1.)&(a.channel=='net')&a.supply.isin([0,1,4])].round(6).to_string(index=False))
    print(pd.DataFrame(audit).round(6).to_string(index=False))
    return v,a
if __name__=='__main__':summarize()
