"""CE. World-level estimands, population selection contrasts and separate persistence."""
from retention_panel import *
from resident_score import linear
from scipy.stats import t
from itertools import permutations
from math import factorial
from collections import defaultdict
import pandas as pd
PRIMARY=['fertile_pair','survival','flow_pair','extra']
GROUPS_CE=['focal','competitor','prey']
def load_ce(g,label,n=None):
    f=CE/g/'design.json';d=get(f);sig=sha(f)
    assert d==design_ce(g)
    batch=d['width'];n=d['n'] if n is None else n
    assert n%batch==0 and n<=d['n']
    data=[];metas=[]
    for i in range(0,n,batch):
        p=path_ce(g,label,i);m=get(p.with_suffix('.json'))
        assert m['label']==label and m['design']==sig and sha(p)==m['sha']
        assert m['start']==i and m['seed']==SEED+100000*d['settings'][label]['h']['block']+i
        assert m['switch']==d['settings'][label]['switch']
        metas.append(m)
        with np.load(p) as z:data.append({k:z[k] for k in z})
    x={k:np.concatenate([r[k] for r in data]) for k in data[0]}
    vet({'c':x['census']},x['summary'],x['by_coordinate'])
    np.testing.assert_array_equal(x['terminal'][...,0],x['census'][:,-1])
    assert np.array_equal(x['census'][:,:-1].sum((1,2)),x['market'][:,0,6])
    np.testing.assert_allclose(x['by_coordinate'][:,0,:,2],x['start'],rtol=1.e-12,atol=1.e-12)
    return x,metas
def measures(y):
    d={k:y[...,j] for j,k in enumerate(SIDES)}
    n=d['census'];l=(n>0)*1.
    actual=l-d['actual']
    v=dict(survival=l,fertile_pair=actual,distinct_pair=actual*n/np.maximum(1.,n-1),
        flow_pair=l-d['uniform'],weighted_pair=l-d['weighted'],pedigree_pair=l-d['pedigree'],shadow_pair=l-d['shadow'],
        extra=d['uniform']-d['actual'],due_weighting=d['uniform']-d['weighted'],
        due_pedigree=d['weighted']-d['pedigree'],due_segregation=d['pedigree']-d['actual'],
        shadow_test=d['shadow']-d['pedigree'],actual_over_pedigree=d['actual']-d['pedigree'],
        actual_over_uniform=d['actual']-d['uniform'],population=n,
        all_ancestors=d['all_ancestors'],unique_founders=d['unique_founders'],alone=d['one_origin_loci'])
    np.testing.assert_allclose(v['fertile_pair'],v['flow_pair']+v['extra'],atol=1.e-12)
    np.testing.assert_allclose(v['extra'],v['due_weighting']+v['due_pedigree']+v['due_segregation'],atol=1.e-12)
    assert v['distinct_pair'].max()<=1.+1.e-12 and v['distinct_pair'].min()>=-1.e-12
    return v
def mutual(z,m=1):
    if len(z)<2:return dict(n=len(z),family=m,estimate=None,low=None,high=None,mcse=None)
    return linear(z,m)
def sym(v):
    a,b=v
    L=a['survival'];M=b['survival'];y=a['fertile_pair'];z=b['fertile_pair']
    p=L.mean();q=M.mean();both=(L*M)>0
    d=dict(p=p,q=q,n=len(L),both=int(both.sum()),gain=int((L>M).sum()),loss=int((L<M).sum()),
           both_none=int(((L+M)==0).sum()),delta=y.mean()-z.mean(),on=y.mean(),off=z.mean())
    if min(p,q)>0.:
        u=y.mean()/p;w=z.mean()/q
        d.update(among_on=u,among_off=w,frequency_part=(p-q)*(u+w)/2.,composition_part=(u-w)*(p+q)/2.)
        assert abs(d['delta']-d['frequency_part']-d['composition_part'])<1.e-12
    if both.any():
        d.update(joint_effect=(y-z)[both].mean(),common_part=np.where(both,y-z,0.).mean(),
          on_only_part=(y*(1-M)).mean(),off_only_part=-(z*(1-L)).mean())
        assert abs(d['delta']-d['common_part']-d['on_only_part']-d['off_only_part'])<1.e-12
    return d
def three_way(data,quantity):
    a=np.array([data[str(i)][quantity] for i in range(8)])
    avg=np.zeros((3,a.shape[-1]))
    for path in permutations(range(3)):
        code=0
        for i in path:
            avg[i]+=a[code|(1<<i)]-a[code];code|=(1<<i)
    avg/=6.
    np.testing.assert_allclose(a[7]-a[0],avg.sum(0),atol=1.e-12)
    return avg
def score_ce(group,n=None,write=True):
    if n is not None:assert not write
    folder=CE/group;d=get(folder/'design.json')
    vals={};paths={};characters={};history=[];meta=[];tests=[];rows=[];full=[];split=[];effect=[];tags=[]
    check=0.;ref=None
    for name in d['labels']:
        x,logs=load_ce(group,name,n);meta+=logs
        y=x['summary'];p=x['by_coordinate'];settings=d['settings'][name];args=settings['h']
        k0=x['start']
        if group=='main':
            if ref is None:ref=k0
            else:np.testing.assert_array_equal(ref,k0)
        z=measures(y)
        item=dict(label=name,source=settings['treatment'],switch=settings['switch'])
        paths[name]=z;vals[name]={k:u[:,-1] for k,u in z.items()}
        flags=z['survival']>0;P=flags.sum(0)
        for t,j in enumerate(AGES_CD):
            record=item|dict(step=j,n=len(y),present=P[t])
            record.update({k:u[:,t].mean() for k,u in z.items()})
            record.update({k+'_live':u[flags[:,t],t].mean() if P[t] else None for k,u in z.items()})
            history.append(record)
            if t==len(AGES_CD)-1:rows.append(record)
        # A per-character origin computation. Extinct endpoints give zero.
        char=z['survival'][:,-1,None]-p[:,-1,:,0]
        np.testing.assert_allclose(char.mean(1),z['fertile_pair'][:,-1],atol=1.e-13)
        characters[name]=char
    if group=='main':
        proposals=[('7','6',q) for q in PRIMARY]+[('7',None,q) for q in ['actual_over_pedigree','actual_over_uniform']]
        proposals+=[(f'{side}{j}','6','fertile_pair') for j in [32,80] for side in ['first','last']]
        assert len(proposals)==10
        for a,b,k in proposals:
            u=vals[a][k];v=0. if b is None else vals[b][k]
            tests.append(dict(treatment='reference',a=a,b='zero' if b is None else b,outcome=k)|linear(u-v,len(proposals)))
        for q in vals['7']:
            for tag,y in zip(GROUPS_CE,three_way(vals,q)):
                effect.append(dict(guild=tag,outcome=q)|linear(y,1))
        contrasts=[(str(i|mask),str(i),GROUPS_CE[j]) for j,mask in enumerate([1,2,4]) for i in range(8) if not (i&mask)]
        contrasts+=[(s,'6','time') for s in AWAKE if len(AWAKE[s])==2]
        contrasts+=[('7','0','all')]
    elif group=='stress':
        contrasts=[(name+'_7',name+'_6',name) for name in STRESS]
        for a,b,label in contrasts:
            for k in PRIMARY:tests.append(dict(treatment=label,a=a,b=b,outcome=k)|linear(vals[a][k]-vals[b][k],4*len(contrasts)))
    trajectory=[]
    for a,b,k in contrasts:
        tag=dict(a=a,b=b,group=k)
        A=vals[a];B=vals[b]
        split.append(tag|sym((A,B)))
        live=A['survival']*B['survival']>0
        for q in A:
            diff=A[q]-B[q]
            for code,y in [('all',diff),('both',diff[live])]:
                full.append(tag|dict(conditional=code,outcome=q)|mutual(y))
        for j,g in enumerate(GENE_NAMES):
            v=characters[a][:,j]-characters[b][:,j]
            tags.append(tag|dict(gene=g)|linear(v,28*len(contrasts)))
        for it,age in enumerate(AGES_CD):
            for q in PRIMARY+['population','unique_founders']:
                trajectory.append(tag|dict(step=age,outcome=q)|linear(paths[a][q][:,it]-paths[b][q][:,it],1))
    counts=np.sum([m['consumers'] for m in meta],axis=0)
    N=sum(m['n'] for m in meta)
    audit=dict(worlds=N,keys=len(next(iter(vals.values()))['survival']),steps=N*264,settings=len(vals),
           consumers=counts.tolist(),opportunities=int(counts[:2].sum())*24,character_draws=sum(m['character_draws'] for m in meta),
           parents=sum(m['parents'] for m in meta),budget=max(m['budget'] for m in meta),transmission=max(max(m['checks'].values()) for m in meta),
           ledger=np.max([m['max_err'] for m in meta],0).tolist(),elapsed_jobs=sum(m['seconds'] for m in meta),ancestry_cpu_s=sum(m['ancestry_s'] for m in meta))
    if write:
        for name,dataset in dict(means=rows,tests=tests,cohorts=history,comparisons=full,symmetry=split,
                                 paths=trajectory,attribution=effect,labels=tags).items():
            if dataset:pd.DataFrame(dataset).to_csv(folder/(name+'.csv'),index=False)
        put(folder/'audit.json',audit)
    tb=pd.DataFrame(tests)
    print(audit,flush=True)
    if group=='stress':print(tb[tb.outcome=='fertile_pair'].round(6).to_string(index=False))
    else:
        print(pd.DataFrame(rows)[['label','n','survival','flow_pair','extra','fertile_pair','fertile_pair_live','shadow_test']].round(6).to_string(index=False))
        print(tb.round(6).to_string(index=False))
        print(next(k for k in split if k['a']=='7' and k['b']=='6'))
    return tb
if __name__=='__main__':
    for group in sys.argv[1:] or ['main','stress']:score_ce(group)
