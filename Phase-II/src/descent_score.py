"""CD2. Score dormant comparisons and traced characters by matched key."""
from descent_panel import *
from resident_score import linear
from scipy.stats import t
import pandas as pd
FOCUS=[3,4,5,6,26,27,19,20,24]
CD_CHANGES=[('weighted','uniform'),('pedigree','weighted'),('actual','pedigree'),
            ('actual','uniform'),('actual','shadow'),('shadow','pedigree')]
def read_cd(g,label,n=None):
    f=CD/g/'design.json';key=sha(f);d=get(f)
    assert d==design_cd(g)
    if n is None:n=d['n']
    q=[];m=[];h=d['settings'][label]
    assert n%d['width']==0
    for i in range(0,n,d['width']):
        p=path_cd(g,label,i);r=get(p.with_suffix('.json'))
        assert sha(p)==r['sha'] and r['start']==i and r['configuration']==h and r['design']==key
        assert r['seed']==SEED+h['h']['block']*100000+i
        m.append(r)
        with np.load(p) as v:q.append({a:v[a] for a in v})
    z={a:np.concatenate([v[a] for v in q]) for a in q[0]}
    vet({'c':z['census']},z['summary'],z['by_coordinate'])
    np.testing.assert_array_equal(z['terminal'][...,0],z['census'][:,-1])
    np.testing.assert_allclose(z['by_coordinate'][:,0,:,2],z['start'],rtol=1.e-12,atol=1.e-12)
    assert np.array_equal(z['census'][:,:-1].sum((1,2)),z['market'][:,0,6])
    return z,m
def compare_cc(name,z):
    h=get(CD/'stress'/'design.json')['settings'][name]
    f=file_cc('stress',h['cell'],h['a'],h['p'],0)
    if not f.exists() or not f.with_suffix('.json').exists():return None
    assert get(f.with_suffix('.json'))['sha']==sha(f)
    delta={'name':name}
    with np.load(f) as q:
        for new,old in [('terminal','terminal'),('start','start'),('end','end'),('receipts','claims'),('market','market')]:
            a=z[new].astype('d');b=q[old].astype('d')
            delta[new]=float(np.max(abs(a-b)/np.maximum(1.,abs(b))))
            if old=='terminal':np.testing.assert_array_equal(a,b)
            else:np.testing.assert_allclose(a,b,rtol=1.e-9,atol=1.e-8)
        np.testing.assert_array_equal(z['census'][:,HISTORY].sum(2),q['trend'][:,:,TAKE.index('focal.n')])
    return delta
def dist(v):
    v=np.asarray(v,'d')
    n=len(v)
    q=np.quantile(v,[.05,.5,.95]) if n else [None]*3
    return dict(n=n,mean=v.mean() if n else None,se=v.std(ddof=1)/np.sqrt(n) if n>=2 else None,
                 p05=q[0],median=q[1],p95=q[2])
def estimate(v,m):
    return linear(v,m) if len(v)>1 else dict(estimate=None,mcse=None,low=None,high=None,n=len(v),family=m)
def score_cd(g,n=None,write=True,strict=False):
    if n is not None:assert not write
    f=CD/g;plan=get(f/'design.json')
    stats=[];tests=[];contrast=[];means=[];individual=[];table=[];records=[];pairs=[];cache={};checks=[]
    for label in plan['labels']:
        z,r=read_cd(g,label,n)
        if g=='stress':
            check=compare_cc(label,z) if n is None else None
            if check:checks.append(check)
            elif strict:raise FileNotFoundError(label)
        records.extend(r)
        Y=z['summary'];Z=z['by_coordinate'];live=Y[...,0]>0;last=live[:,-1]
        assert (np.diff(live.astype(int),axis=1)<=0).all()
        extinct=(z['census'].sum(2)==0);lifetimes=(~extinct).sum(1)
        ctl=plan['settings'][label]
        tag=dict(condition=label)
        tag2=tag|dict(seed=r[0]['seed'],n=len(last),survival=last.mean(),n_end=int(last.sum()))
        s={k:Y[:, -1, j] for j,k in enumerate(SIDES)}
        stats.append(tag2|dict(average_end=s['census'].mean(),mean_lifetime=lifetimes.mean(),
            extinct_by_32=extinct[:,32].mean(),extinct_by_132=extinct[:,132].mean(),
            matched_cc=g=='stress'))
        cache[label]=dict(survival=last.astype('d'),**s)
        for it,age in enumerate(AGES_CD):
            q={k:Y[:,it,j] for j,k in enumerate(SIDES)}
            for sample in ('present','terminal_survivor'):
                ok=live[:,it] if sample=='present' else last
                for k in SIDES:
                    means.append(tag|dict(step=age,sample=sample,metric=k)|dist(q[k][ok]))
            for u,v in CD_CHANGES:
                m=33 if g=='main' and it==len(AGES_CD)-1 else 1
                row=tag|dict(step=age,group='all',a=u,b=v)|estimate((q[u]-q[v])[live[:,it]],m)
                contrast.append(row)
                if m>1:tests.append(row)
        for k,gene in enumerate(GENE_NAMES):
            focus=g=='main' and label=='weighted' and k in FOCUS
            coord=Z[last,-1,k];expected=s['pedigree'][last];sort=coord[:,2]-z['start'][last,k]
            final=z['end'][last,k]-z['start'][last,k]
            base=tag|dict(step=264,group=gene)
            row=base|dict(a='actual',b='pedigree')|estimate(coord[:,0]-expected,33 if focus else 1)
            contrast.append(row)
            if focus:tests.append(row)
            for key,v in dict(H=coord[:,0],origins=coord[:,1],founders=sort,change=final,
                           residual=final-sort,one=(coord[:,1]==1)*1.,endpoint=z['end'][last,k]).items():
                individual.append(base|dict(metric=key)|dist(v))
        table.append(tag2|{k:np.mean(v[last]) if last.any() else None for k,v in s.items()})
    main=g=='main'
    dlist=[('weighted','uniform'),('weighted_fixed','uniform_fixed'),('weighted','weighted_fixed'),('uniform','uniform_fixed')] if main else [
        (x,'reference') for x in plan['labels'][1:]]
    for a,b in dlist:
        u,v=cache[a],cache[b];both=(u['survival']*v['survival'])>0
        for k,p in u.items():
            q=v[k];ok=both if k not in ['survival','census'] else np.ones(len(q),bool)
            pairs.append(dict(a=a,b=b,metric=k,both_required=k not in ['survival','census'])|estimate((p-q)[ok],1))
    if main:assert len(tests)==33
    count=sum(m['n'] for m in records)
    active=np.sum([m['consumers'] for m in records],axis=0)
    audit=dict(n=count,records=count*264,primary_worlds=count if main else 0,cc_replays=0 if main else count,
           confirmed_checks=len(checks),conditions=len(table),draws=sum(r['tags'] for r in records),
           parents=sum(r['parents'] for r in records),opportunities=int(active[:2].sum())*24,consumers=active.tolist(),
           max_ledger=np.max([r['ledger'] for r in records],0).tolist(),budget=max(r['worst'] for r in records),
           worst_identity=max(max(r['checks'].values()) for r in records))
    if write:
        for name,d in dict(tests=tests,timeline=means,cohorts=stats,summary=table,characters=individual,
                            pairs=pairs,contrasts=contrast,replay=checks).items():
            if d:pd.DataFrame(d).to_csv(f/(name+'.csv'),index=False)
        put(f/'audit.json',audit)
    print(audit,flush=True)
    print(pd.DataFrame(table)[['condition','n_end','survival','uniform','weighted','pedigree','actual','shadow','all_ancestors','unique_founders','one_origin_loci']].round(5).to_string(index=False),flush=True)
    if main:print(pd.DataFrame(tests).round(6).to_string(index=False),flush=True)
    return table,tests
if __name__=='__main__':
    for g in sys.argv[1:] or ['main','stress']:score_cd(g)
