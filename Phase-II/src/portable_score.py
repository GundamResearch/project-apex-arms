"""BQ11. Pair-level contrasts and order-averaged substitutions with two nested levels."""
from portable import *
from resident_score import linear
from itertools import permutations
from math import comb,factorial
from fractions import Fraction
import sys
OUT=['alive','area','expected']
MID=['early','terminal','body_mass','collected','injury','adequacy','held']
CHANNELS=OUT+MID
def readfile(f,sig):
    meta=get(f.with_suffix('.json'))
    assert meta['design']==sig and meta['sha']==sha(f)
    with np.load(f) as x:z={k:x[k] for k in x}
    return meta,z
def join(rows):
    return {k:np.concatenate([q[k] for q in rows]) for k in rows[0]}
def prepare(group,count=None):
    folder=PORT/group
    book=folder/'plan.json'
    p=design0(group);assert get(book)==p
    sig=sha(book)
    offlist=list(range(0,2*p['pairs'],N))
    if count is not None:offlist=offlist[:count]
    pre=[];before=[];post=[];z={};support=[];q0=0.
    for off in offlist:
        m,w=readfile(file(group,off),sig)
        assert digest(w['stock'])==m['initial'] and m['naive']==digest(w['naive'])
        assert m['key']==VAULT+1000000*p['block']+100000+off
        assert m['sites']==digest(w['census'].astype('u4'))
        assert w['used'].shape==(N,) and np.array_equal(w['used'][::2],w['used'][1::2])
        cnt=w['census'][:,:,0].sum(1)
        np.testing.assert_array_equal(w['used'],(cnt>=6)&(cnt[np.arange(N)^1]>=6))
        if group=='replay':
            ctrl=get(file('precision',off).with_suffix('.json'))
            assert ctrl['initial']==m['initial'] and ctrl['sites']==m['sites']
        pre.append(w);before.append(m)
    sources=join(pre)
    valid=sources['used'];ok=valid[::2]
    identity={}
    assert ok.sum()>0
    for j,r in enumerate(p['conditions']):
        q=[];mask=r['mask'];policy=r['policy']
        use=np.zeros(26,'?')
        if mask>=0:
            for a,parts in enumerate(PARTS.values()):use[parts]=bool(mask&(1<<a))
        for v,off in enumerate(offlist):
            m,x=readfile(file(group,off,j),sig)
            assert m['first']==off and m['cell']==j
            assert m['key']==VAULT+1000000*p['block']+off+50000*int(group=='replay')
            if mask<0:sample=pre[v]['stock']
            else:sample=np.where(use[None,None,:],pre[v]['stock'][np.arange(N)^1],pre[v]['naive'])
            assert digest(np.ascontiguousarray(sample))==m['genotype'],(group,mask,j,v)
            assert np.allclose(x['votes']*16384,np.round(x['votes']*16384))
            assert np.array_equal(x['initial']*131072,np.rint(x['initial']*131072))
            assert m['gap']>0.
            q0=max(q0,float(abs(x['initial']-x['smooth']).max()))
            if 'population' in x:
                np.testing.assert_array_equal(x['population'].sum(1),x['exposure'])
                np.testing.assert_array_equal(x['population'][:,32],x['early'])
            q.append(x);post.append(m)
        x=join(q)
        if group=='zero':
            for k in x:
                np.testing.assert_array_equal(x[k],identity.setdefault(k,x[k]))
        y=x['start']
        assert np.array_equal(y[:,0],valid*6.)
        assert not (x['terminal'][~valid,0]>0).any()
        def entry(name):return y[:,REPORT.index('focal.'+name)]/6.
        host=np.column_stack([x['terminal'][:,0]>0,x['exposure'],x['initial'],x['early']>0,
            x['terminal'][:,0],entry('kg_body'),entry('fresh')+entry('shared'),entry('injury'),entry('ratio'),entry('held')]).astype('f8')
        assert not host[~valid].any()
        z[policy,mask]=host
        b=host[valid].mean(0)
        support.append(dict(group=group,j=j,policy=policy,mask=mask,placed=int(valid.sum()),retained=int(host[:,0].sum()),
              **dict(zip(CHANNELS,b))))
    def counts(rows,steps):
        n=sum(v['subjects'] for v in rows)
        y=np.sum([r['breeders'] for r in rows],0).astype('i8')
        return dict(attempts=n,steps=n*steps,breeders=y.tolist(),turns=24*int(y[:2].sum()),seconds=sum(v['seconds'] for v in rows),
            worst=np.max([r['max_err'] for r in rows],0).tolist())
    info=dict(group=group,design=sig,pairs=len(ok),eligible=int(ok.sum()),pre=counts(before,132),post=counts(post,264),rounding=q0)
    assert q0<=8*64/2**24
    return z,ok,info,pd.DataFrame(support)
def order_coeff():
    keys=required();idx={v:k for k,v in enumerate(keys)}
    direct=np.zeros((len(PARTS),len(keys)),dtype='i8')
    formula=np.zeros_like(direct,dtype='f8')
    macro=np.zeros((4,len(keys)),dtype='f8')
    for group,members in enumerate(GROUPS_H):
        for m in subsets(FLAGS[:group]+FLAGS[group+1:]):
            before=sum(1 for f in FLAGS if (f&m)==f)
            weight=Fraction(1,4*comb(3,before))
            macro[group,idx[m]]-=float(weight);macro[group,idx[m+FLAGS[group]]]+=float(weight)
            for j in members:
                for q in subsets([1<<r for r in members if r!=j]):
                    w=weight/Fraction(len(members)*comb(len(members)-1,q.bit_count()))
                    formula[j,idx[m+q]]-=float(w)
                    formula[j,idx[m+q+(1<<j)]]+=float(w)
        # Compute direct order counts without using the formula or subsets.
        for parent_order in permutations(range(4)):
            m=0
            for i in parent_order:
                if i==group:break
                m+=FLAGS[i]
            for local_order in permutations(members):
                z=m
                for j in local_order:
                    direct[j,idx[z]]-=1;z+=1<<j;direct[j,idx[z]]+=1
                assert z==m+FLAGS[group]
        den=factorial(4)*factorial(len(members))
        np.testing.assert_allclose(formula[members],direct[members]/den,rtol=0.,atol=1.e-16)
        np.testing.assert_allclose(macro[group],formula[members].sum(0),atol=1.e-16)
    assert abs(formula.sum(1)).max()<1.e-13
    return keys,idx,formula,macro,direct
def account(group,x,ok):
    keys,index,a,b,direct=order_coeff()
    data=np.stack([x['whole',k].reshape(-1,2,len(CHANNELS)).mean(1)[ok] for k in keys])
    nt=len(keys);n=ok.sum()
    assert len(data)==nt
    q=data.reshape(nt,-1)
    effect=(a@q).reshape(14,n,-1)
    broad=(b@q).reshape(4,n,-1)
    # For three primary outcomes, evaluate direct permutations in integer arithmetic
    # over the exact 2^-18 grid of pair averages. Check that overflow is impossible.
    iv=np.rint(data[:,:,:3]*2**18).astype('i8')
    np.testing.assert_array_equal(iv/2**18,data[:,:,:3])
    assert int(abs(iv).max())*int(abs(direct).sum(1).max())<2**61
    total=(direct@iv.reshape(nt,-1)).reshape(len(PARTS),n,3)
    err=float(abs(effect.sum(0)-(data[index[FULL]]-data[index[0]])).max())
    for k,group0 in enumerate(GROUPS_H):
        check=total[group0]/(2**18*24*factorial(len(group0)))
        err=max(err,float(abs(check-effect[group0,:,:3]).max()),float(abs(broad[k]-effect[group0].sum(0)).max()))
    assert err<1.e-7
    rows=[];coarse=[]
    for j,key in enumerate(CHANNELS):
        label=dict(group=group,outcome=key,naive=data[index[0],:,j].mean(),foreign=data[index[FULL],:,j].mean())
        nc=42 if j<3 else len(MID)*14
        for u,group0 in enumerate(GROUPS_H):
            coarse.append(label|dict(part=list(BLOCKS)[u])|linear(broad[u,:,j],12 if j<3 else 28))
            for k in group0:
                mask=1<<k
                alone=data[index[mask],:,j]-data[index[0],:,j]
                last=data[index[FULL],:,j]-data[index[FULL-mask],:,j]
                rows.append(label|dict(group0=list(BLOCKS)[u],part=list(PARTS)[k],alone=alone.mean(),last=last.mean(),
                       alone_se=alone.std(ddof=1)/np.sqrt(n),last_se=last.std(ddof=1)/np.sqrt(n))|linear(effect[k,:,j],nc))
    return pd.DataFrame(rows),pd.DataFrame(coarse),err
def ordinary(group,x,ok):
    out=[]
    for tag in sorted({y[0] for y in x}):
        for label,k0,k1 in [('home',-1,FULL),('portable',FULL,0),('combined',-1,0)]:
            a=x[tag,k0].reshape(-1,2,len(CHANNELS));b=x[tag,k1].reshape(-1,2,len(CHANNELS))
            for row,selected in [('eligible',ok),('attempted',np.ones_like(ok))]:
                for j,key in enumerate(CHANNELS):
                    z=(a-b)[selected,:,j]
                    main=group=='precision' and row=='eligible' and label!='combined' and j<3
                    v=linear(z.mean(1),12 if main else 1)
                    v.update(group=group,policy=tag,contrast=label,denominator=row,measure=key,primary=main,
                         mean_a=a[selected,:,j].mean(),mean_b=b[selected,:,j].mean(),same=(z.mean(1)==0.).sum(),
                         agree_positive=(z.mean(1)>0.).sum(),agree_negative=(z.mean(1)<0.).sum(),
                         host_correlation=np.corrcoef(z.T)[0,1] if z.std(0).min()>0 else np.nan)
                    if j==0:v.update(inside=(v['low']>-.025 and v['high']<.025),distinct=(v['low']>0. or v['high']<0.))
                    out.append(v)
    return pd.DataFrame(out)
def run(group):
    folder=PORT/group
    x,ok,meta,support=prepare(group)
    support.to_csv(folder/'means.csv',index=False)
    if group in ('nested','soft'):
        e,b,err=account(group,x,ok)
        e.to_csv(folder/'owen.csv',index=False)
        b.to_csv(folder/'blocks.csv',index=False)
        meta['decomposition_error']=err
        print(e[e.outcome=='alive'][['part','estimate','low','high','alone','last']].round(5).to_string(index=False))
    else:
        v=ordinary(group,x,ok)
        v.to_csv(folder/'contrasts.csv',index=False)
        print(v[(v.denominator=='eligible')&(v.measure=='alive')&(v.contrast!='combined')][['group','policy','contrast','n','mean_a','mean_b','estimate','low','high','inside']].round(6).to_string(index=False))
    put(folder/'counts.json',meta)
    print(meta,flush=True)
if __name__=='__main__':
    for name in sys.argv[1:] or SESSIONS:run(name)
