"""BQ8–9. World-key decomposition with a direct integer re-sum over permutations."""
from prey_panel import *
from resident_score import linear
from window_scores import paired
from itertools import permutations,combinations
from math import comb,factorial
PRIMARY=('recruits','alive','cumulative')
def contributions(v,d):
    assert v.shape[0]==1<<d and v.ndim==2
    n=v.shape[1]
    weights=np.zeros((d,len(v)))
    for i in range(d):
        for mask in range(len(v)):
            if mask&(1<<i):continue
            w=1./(d*comb(d-1,mask.bit_count()))
            weights[i,mask]-=w
            weights[i,mask|(1<<i)]+=w
    out=weights@v
    # Distinct implementation. Outcomes are all multiples of 64/2**23 or integers.
    iv=np.rint(v*2**17).astype('i8')
    np.testing.assert_array_equal(iv/2**17,v)
    report=np.zeros((d,n),'i8')
    for order in permutations(range(d)):
        k=0
        for i in order:
            t=k+2**i
            report[i]+=iv[t]-iv[k];k=t
    target=report/(factorial(d)*2**17)
    error=max(float(abs(out-target).max()),float(abs(out.sum(0)-(v[-1]-v[0])).max()))
    assert error<1.e-8
    return target,error
def interacts(v,i,j):
    q=np.arange(len(v))
    a=1<<i;b=1<<j
    k=q[(q&(a|b))==0]
    return (v[k+a+b]-v[k+a]-v[k+b]+v[k]).mean(0)
def outcomes(q):
    n=q['census'][:,:,0].astype('f8')
    first=q['first']
    assert (n[:,0]==40).all()
    use=['seen','large','pursue','intercept','kill','injury','dental','fresh','shared','need','ratio','fitness','work','held','smallkg','kg']
    return dict(recruits=q['offspring'][:,0],alive=(n[:,-1]>0).astype('f8'),cumulative=n[:,:-1].sum(1),
      first=n[:,1],early=(n[:,32]>0).astype('f8'),count=n[:,-1],prey0=q['census'][:,-1,2],
      prey1=q['census'][:,-1,3],competitors=q['census'][:,-1,1])|{a:first[:,FIELDS['focal.'+a]]/40 for a in use}
def summary(y):
    out={};col=FIELDS
    for group in GUILDS[1:]:
        n=y[:,col[group+'.n']]
        use=n>0
        out[group+'.n']=n.mean()
        out[group+'.present']=use.sum()
        traits=['kg_body','vigil','armor','escape','diet'] if group!='rival' else ['kg_body','head','carrion','detour','learn','retain','fitness']
        for t in traits:
            out[group+'.'+t]=np.mean(y[use,col[group+'.'+t]]/n[use]) if use.any() else np.nan
    return out
def score(g):
    path=HERE/g
    source=path/'plan.json';book=get(source);sig=sha(source)
    assert book==json.loads(json.dumps(plan(g)))
    d=len(book['features']);m=book['n']
    priors=[];dynamics=[];info=[];rows=[];logs=[];history=[];pairs=[];effects=[];interaction=[]
    ix=list(range(0,m,book['width']));err=0.
    for name in book['conditions']:
        occupancy={};founder={};tokens={};meas={}
        for i in ix:
            fp=path/f'prior_{name}_{i:04d}.npz';meta=get(fp.with_suffix('.json'))
            assert sha(fp)==meta['sha'] and meta['design']==sig
            priors.append(meta)
            with np.load(fp) as z:
                pop=z['pop'].astype('u4')
                assert meta['site']==digest(pop[:,:,1:])
                occupancy[i]=meta['site'],pop[:,:,1:].sum(1),z['parts']
                for j,who in enumerate(GUILDS[2:]):
                    n=pop[:,:,j+2].sum(1);ok=n>0
                    def frac(tbl):
                        return (tbl[ok]/n[ok]).mean() if ok.any() else np.nan
                    info.append(dict(setting=name,chunk=i,guild=who,count=n.mean(),occupied=ok.sum(),width=len(n),
                       at_lower=frac(z['walls'][:,j,1]),at_upper=frac(z['walls'][:,j,0]),
                       logm=frac(z['parts'][:,j,0])))
        for code in book['codes']:
            records=[];identity=dict(setting=name,mask=code)
            for i in ix:
                file=path/f'{name}_{i:04d}_{code:02d}.npz';a=get(file.with_suffix('.json'))
                assert (sha(file)==a['sha'] and a['design']==sig and a['mask']==code and a['offset']==i
                      and a['site']==occupancy[i][0] and a['label']==name and a['n']==book['width'])
                assert a['seed']==worlds(config(g,name),i,1)[0].seed and founder.setdefault(i,a['founder'])==a['founder']
                with np.load(file) as z:q={t:z[t] for t in z.files}
                np.testing.assert_array_equal(q['census'][:,0,1:],occupancy[i][1])
                y=q['first']
                for j,label in enumerate(GUILDS[2:]):
                    for h,trait in enumerate(HG):
                        z=2*j+int(h>0) if g=='guild' else h
                        on=code>>z&1
                        x=y[:,FIELDS[label+'.'+trait]]
                        ref=tokens.setdefault((j,h,on,i),x)
                        np.testing.assert_array_equal(x,ref)
                        if on:np.testing.assert_allclose(x,occupancy[i][2][:,j,h],rtol=1.e-12,atol=5.e-10)
                ct=y[:,[FIELDS['rival.'+k] for k in AG]]
                np.testing.assert_array_equal(ct,tokens.setdefault(('r',code>>(d-1)&1,i),ct))
                records.append(q);logs.append(a)
            q={k:np.concatenate([x[k] for x in records]) for k in records[0]}
            obs=outcomes(q)
            assert len(obs['alive'])==m
            meas[code]=obs
            rows.append(identity|{k:x.mean() for k,x in obs.items()}|dict(total=m,surviving=int(obs['alive'].sum()))|summary(q['first']))
            for j,t0 in enumerate(OBSERVE):
                item=dict(update=t0)
                for i,k in enumerate(RECENT):
                    u=k.split('.')[0];z=q['path'][:,j,i].astype('f8')
                    if u!='food' and not k.endswith('.n'):
                        cnt=q['census'][:,t0,GUILDS.index(u)]
                        z=z[cnt>0]/cnt[cnt>0]
                    item[k]=z.mean() if len(z) else np.nan
                history.append(identity|item)
        final=2**d-1;whole=2**(d-1)-1
        if g=='diet':contrast=[(1,0),(31,1),(31,0),(32,0),(63,0)]
        else:contrast=sorted(set([(final,0),(whole,0)]+[(1<<i,0) for i in range(d)]+[(final,final-(1<<i)) for i in range(d)]))
        nfam=len(contrast)*len(book['conditions'])
        for a,b in contrast:
            for u in PRIMARY:
                first=meas[a][u];second=meas[b][u]
                z=dict(setting=name,endpoint=u,a=a,b=b,mean_a=first.mean(),mean_b=second.mean())|linear(first-second,nfam)
                if u=='alive':z.update(paired(first,second,nfam))
                pairs.append(z)
        if g!='diet':
            for u in PRIMARY:
                v=np.stack([meas[j][u] for j in range(final+1)])
                matrix,res=contributions(v,d);err=max(res,err)
                for i,key in enumerate(book['features']):
                    effects.append(dict(group=g,endpoint=u,trait=key)|linear(matrix[i],3*d))
                for i,j in combinations(range(d),2):
                    a,b=[book['features'][v0] for v0 in (i,j)]
                    interaction.append(dict(group=g,endpoint=u,a=a,b=b)|linear(interacts(v,i,j),3*comb(d,2)))
    def summarize(blocks):
        sums=np.sum([a['breeders'] for a in blocks],axis=0).astype('int64')
        return dict(histories=sum(x['n'] for x in blocks),steps=sum(x['epochs']*x['n'] for x in blocks),
            living_slots=sums.tolist(),turns=int(sums[:2].sum())*24,elapsed=sum(x['elapsed'] for x in blocks),
            max_err=np.max([x['err'] for x in blocks],0).tolist())
    review=dict(panel=g,prior=summarize(priors),followup=summarize(logs),shapley_error=err,paired=m)
    for k,values in [('means',rows),('walls',info),('pairs',pairs),('contributions',effects),('two_way',interaction)]:
        if values:pd.DataFrame(values).to_csv(path/(k+'.csv'),index=False)
    pd.DataFrame(history).to_csv(path/'profiles.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    put(path/'summary.json',review)
    print(review,flush=True)
    if effects:print(pd.DataFrame(effects).round(5).to_string(index=False),flush=True)
    else:print(pd.DataFrame(rows).pivot(index='setting',columns='mask',values='surviving').to_string(),flush=True)
if __name__=='__main__':
    for g in ['split','guild','diet']:score(g)
