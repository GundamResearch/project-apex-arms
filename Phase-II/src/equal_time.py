"""BM5. Gateway timing under common duration of follow-up."""
from gateways import *
from palaeo import E,AGES
BM5=BH/'aftermath'
PHASE=['front','native','back','spaced','constant_strength','shore','margin','buffer','unknown','arctic','balanced','balanced_margin','balanced_buffer']
NREP=256
def branches():
    return [r|dict(rule=k) for r in designs() if r['force']=='historic' and r['rule']=='native' for k in PHASE]
@lru_cache(maxsize=32)
def transfer(rule):
    q=pathway('native')
    if rule in ('native','front','back','spaced'):return pathway(rule)
    r=restore(q)
    if rule=='constant_strength':activate=any_cross(q)
    else:
        xy=pd.read_csv(E/'coast_vectors.csv').set_index('age')
        assert (xy[['alaska','siberia']]==1).all().all()
        levels=xy.lo.reindex(AGES,fill_value=200. if rule=='unknown' else -2000.)
        pick=np.argmin(abs(AGES[None,:]-TICKS[:,None]),axis=1)
        bound=20. if rule.endswith('margin') else (-20. if rule.endswith('buffer') else 0.)
        activate=(levels.to_numpy()[pick]>bound)
        assert activate.sum()>0
    old=any_cross(q)
    p=q[old].mean(0)
    if rule.startswith('balanced'):p=p*old.sum()/activate.sum()
    if rule=='arctic':
        r[activate,5,6]=p[5,6]
        r[activate,6,5]=p[6,5]
    else:
        r[activate,:6,6:]=p[:6,6:]
        r[activate,6:,:6]=p[6:,:6]
    r=rebalance(r)
    if rule.startswith('balanced') or rule=='constant_strength':
        np.testing.assert_allclose(r.sum(0),q.sum(0),atol=2e-12)
    return r
def plan():
    summary=[]
    for rule in PHASE:
        r=transfer(rule)
        t=np.flatnonzero(any_cross(r))
        assert not np.any(r[t[-1]+1:,:6,6:]>0.)
        summary.append(dict(rule=rule,last=int(t[-1]+1),first=int(t[0]+1),count=len(t),fee=float(r[:,:6,6:].sum()),
          opposite=float(r[:,6:,:6].sum()),min_entry=float(r.min()),marginal=float(np.max(abs(r.sum(2)-1.)))))
    return dict(design=branches(),rules=summary,common=96,shifts=[0,16,48,96],rep=NREP)
def reopening(s,r,n):
    # Use a separate section on each shared tape from 264 through 359.
    pp=transfer(r['rule'])
    limit=np.flatnonzero(any_cross(pp))[-1]+1
    values=[initialize(r|dict(rule='native'),7000+i) for i in range(n)]
    configured(s,values)
    xp=s.xp
    s.road[:]=xp.asarray(pp[:,None])
    res=s.run(times=[0,int(limit)-1] if limit>1 else [0],finish=limit)
    s.index=264;s.steps=264+96
    s.road=xp.concatenate([s.road,xp.broadcast_to(xp.asarray(restore(pathway('native'))[-96:,None]),(96,n,8,8))])
    s.env=xp.concatenate([s.env,s.env[-96:]])
    post=s.run(times=[264,279,311,359])
    assert np.array_equal(post['qc'][0,:,:,:4],res['terminal'])
    live=np.concatenate([res['qc'][...,0],post['qc'][...,0],post['terminal'][None,:,:,0]])
    east=live[:,:,6:].sum(2)
    obs=east>0.
    assert not np.any(np.diff(obs[limit:].astype(int),axis=0)>0)
    first=np.where(obs.any(0),obs.argmax(0),-1)
    assert not np.any(first>limit)
    q=np.concatenate([res['qc'],post['qc']])
    v=live[limit+np.array([0,16,48,96])].transpose(1,0,2)
    a=dict(first=first.astype('i2'),focal=v.astype('u2'),east=east.astype('u2'),start=res['terminal'].astype('u2'),
          east_time=obs[:limit].sum(0).astype('u2'),terminal=post['terminal'].astype('u2'),
          stay=obs[limit:].sum(0).astype('u2'),adult=post['snapshot'].sum(2).transpose(1,0,2))
    b=dict(label=r,n=n,first=values[0].seed,last=values[-1].seed,limit=int(limit),
        steps=int(q.shape[0]),actors=q[...,:4].sum((0,1,2)).tolist(),peak=q[...,7:12].max((0,1,2)).tolist())
    return a,b
def run():
    BM5.mkdir(exist_ok=True,parents=True)
    book=plan()
    f=BM5/'plan.json'
    if f.exists():assert get(f)==book
    else:put(f,book)
    digest=sha(f);t0=perf_counter()
    with Meter(.75) as m:
        s=Simulator()
        for i,r in enumerate(book['design']):
            tag=BM5/f'g{i:03d}.npz'
            if tag.exists() and tag.with_suffix('.json').exists():
                b=get(tag.with_suffix('.json'))
                assert b['sha']==sha(tag) and b['design']==digest and b['label']==r
                continue
            m.active=tag.stem;t=perf_counter()
            a,b=reopening(s,r,NREP)
            b.update(design=digest,elapsed=perf_counter()-t)
            checkpointer(tag,b,a)
            if i%4==0 or i+1==len(book['design']):
                print(i+1,len(book['design']),r['rule'],b['limit'],round(b['elapsed'],2),round(perf_counter()-t0,2),flush=True)
                if m.records:dump(BM5/('device_'+m.stamp.replace(':','-')+'.csv'),m.records)
    put(BM5/('run_'+m.stamp.replace(':','-')+'.json'),dict(model=model(),stats=m.stats()))
if __name__=='__main__':run()
