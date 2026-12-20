"""CH2. Paired history is the independent unit. Never weight by surviving hunters."""
from evasion_panel import *
from resident_score import linear
from scipy.stats import beta
def loading(g,plan,sig,j,policy,link,n):
    pieces=[];trace=[]
    h=plan['cells'][j]
    assert 0<n<=plan['n'] and n%plan['width']==0
    for off in range(0,n,plan['width']):
        f=file_ch(g,j,policy,link,off)
        m=get(f.with_suffix('.json'))
        assert m['link']==link and m['policy_ch']==policy and m['design']==sig and m['cell']==j
        assert m['sha']==sha(f)
        with np.load(f) as f0:part={k:f0[k] for k in f0.files}
        validate_ch(h,part,m,plan['width'],off)
        pieces.append(part);trace.append(m)
    a={k:np.concatenate([p[k] for p in pieces]) for k in pieces[0] if k!='series_ch'}
    means=np.mean([p['series_ch'] for p in pieces],axis=0)
    for t,(start,end) in enumerate(SLICES.values()):
        np.testing.assert_allclose(a['evo'][:,t].mean(0),means[start:end].mean(0),atol=5.e-12,rtol=5.e-14)
    return a,means,trace
def result_ch(a,series):
    v={k[4:]:q for k,q in a.items() if k.startswith('out_')}
    for i,phase in enumerate(SLICES):
        x=a['evo'][:,i].mean(1)
        for j,k in enumerate(ACCOUNT):
            v[phase+'_'+k]=x[:,j]
    means={k:float(x.mean()) for k,x in v.items()}
    for j,k in enumerate(['grazer','browser']):
        for q,u in enumerate(SLICES):
            means.update({k+'_'+u+'_'+x:float(a['evo'][:,q,j,i].mean()) for i,x in enumerate(ACCOUNT)})
    for i,name in enumerate(GENE_NAMES):
        means['endpoint_'+name]=float(a['end'][:,i].mean())
        means['selection_'+name]=float(a['contributions'][:,i,1].mean())
    return v,means
def ch_profile(g,j,plan,sig,n):
    h=plan['cells'][j];notes=[];cells=[];values={};means=[]
    opener=None;probes={};deviations=0.
    for policy,link in product(plan['policies'],LINK):
        x,p,meta=loading(g,plan,sig,j,policy,link,n)
        ident=dict(cell=j,name=h['name'],policy=policy,link=link)
        notes+=meta
        v,averages=result_ch(x,p)
        values[policy,link]=v
        means.append(ident|dict(n=n)|averages)
        for t0 in range(264):
            cells.append(ident|dict(update=t0)|{g1+'_'+g2:p[t0,k1,k2] for k1,g1 in enumerate(['grazer','browser']) for k2,g2 in enumerate(ACCOUNT)})
        before=[x[k] for k in ['start','start_sd','opening']]+[x['evo'][:,0,:,[0,1,2,5,7,8,10]]]
        if opener is None:opener=before
        for a,b in zip(opener,before):np.testing.assert_array_equal(a,b)
        if h['name'] in ('fixed','silent'):
            if link=='attached':probes=x
            else:
                for key,block in x.items():np.testing.assert_array_equal(block,probes[key],err_msg=key)
        deviations=max(deviations,float(np.max(abs(p[:,:,:3].sum(2)-p[:,:,8]))))
    assert deviations<2.e-12
    return values,means,cells,notes,deviations
def comparison_ch(measures,policies):
    pairs={}
    for k in measures['active','attached']:
        q=lambda p,link:measures[p,link][k]
        coupling={p:q(p,'attached')-q(p,'borrowed') for p in policies}
        pairs[k,'match']=coupling['active']
        for p in policies[1:]:
            for l in LINK:pairs[k,l+'_'+p]=q('active',l)-q(p,l)
            pairs[k,'match_'+p]=coupling[p]
            pairs[k,'interaction_'+p]=coupling['active']-coupling[p]
    maxerr=0.
    for window in SLICES:
        for y,con in pairs:
            if y!=window+'_X':continue
            residual=sum(pairs[window+'_'+q,con] for q in ['X','W','V'])-pairs[window+'_alive',con]
            maxerr=max(maxerr,float(np.max(abs(residual))))
    assert maxerr<2.e-13
    return pairs,maxerr
def estimands_ch(group):
    main=[]
    for t in ('early','late'):
        main.append((t+'_X','match'))
        for name in ('X','W','V'):main.append((t+'_'+name,'interaction_paid_B'))
    for policy in (KINDS[1:] if group=='main' else ['paid_B','silent_F']):
        main.append(('persistence','interaction_'+policy))
    return main
def assess_ch(a,k,m):
    e=linear(a,m);single=linear(a,1)
    discord=int(np.count_nonzero(a))
    r=e|dict(individual_low=single['low'],individual_high=single['high'],positive=int((a>0.).sum()),
            negative=int((a<0.).sum()),sd0=int(e['mcse']==0.),
            resolved=int(e['mcse']!=0 and (e['low']>0 or e['high']<0)))
    if k=='persistence':
        upper=beta.isf(.025/m,discord+1,len(a)-discord) if discord<len(a) else 1.
        r.update(discordance_upper=upper)
    else:r.update(discordance_upper='')
    return r
def score_ch(group,n=None,jmax=None,write=True):
    if n is not None or jmax is not None:assert not write
    root=CH/group;f=root/'design.json'
    plan=get(f);sig=sha(f);tests=estimands_ch(group)
    family=len(tests)*len(plan['cells']);assert family==(12 if group=='main' else 260)
    n=n or plan['n']
    rows=[];detail=[];averages=[];paths=[];metadata=[];charges=[]
    for j,h in enumerate(plan['cells'][:jmax]):
        by_key,mean,series,ms,rounding=ch_profile(group,j,plan,sig,n)
        a,err=comparison_ch(by_key,plan['policies'])
        for k,contrast in tests:
            r=dict(cell=j,name=h['name'],outcome=k,contrast=contrast)|assess_ch(a[k,contrast],k,family)
            rows.append(r)
        # Family = 1 means a descriptive paired interval in the diagnostic appendix.
        for (k,contrast),v in a.items():
            detail.append(dict(cell=j,name=h['name'],outcome=k,contrast=contrast)|assess_ch(v,k,1))
        metadata+=ms;averages+=mean;paths+=series;charges.append(max(rounding,err))
        print('CH',j,h['name'],'primary',sum(int(r['resolved']) for r in rows[-len(tests):]),'decomposition',max(rounding,err),flush=True)
        if group=='main':
            for r in rows:print(r['outcome'],r['contrast'],*(round(r[k],8) for k in ('estimate','low','high')),flush=True)
    if write:
        assert len(rows)==family
        for title,items in [('tests',rows),('means',averages),('profiles',paths),('descriptive',detail)]:dump(root/(title+'.csv'),items)
        book=dict(worlds=sum(m['n'] for m in metadata),trials=len(averages),batches=len(metadata),turns=24,
                  contacts=int(24*sum(m['breeders'][0]+m['breeders'][1] for m in metadata)),
                  families=family,max_error=max(charges),updates=264,keys=n,
                  max_transmission=max(m['checks']['sum'] for m in metadata),
                  max_market=max(m['market_error'] for m in metadata),
                  max_check=max(m['harvest_error'] for m in metadata),
                  breeder_exposure=np.sum([m['breeders'] for m in metadata],0).astype('i8').tolist(),
                  **{k:max(m['ch'][k] for m in metadata) for k in ('effect_round','effect_repeat','identity')},
                  **{k:sum(m['ch'][k] for m in metadata) for k in ('units','local','strikes','observed','empty_votes','zero_hit')})
        assert book['worlds']==n*len(averages)
        put(root/'checks.json',book);print(book,flush=True)
    return rows,averages,detail
if __name__=='__main__':
    for g in sys.argv[1:] or ('main','stress'):score_ch(g)
