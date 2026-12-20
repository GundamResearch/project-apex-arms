"""BM5. Matched unconditional and exposed outcomes, with no re-colonization."""
from equal_time import *
from world_score import rowdiff,safe,means,writegzip
def score(r,x,b):
    t=x['first'];limit=b['limit'];n=x['focal']
    obs=x['east']
    w=x['start'][:,:,0];live=w.sum(1)>0.
    t0=n[:,:,6:].sum(2)
    np.testing.assert_array_equal(n[:,0],w)
    assert obs.shape==(limit+96+1,b['n'])
    np.testing.assert_array_equal(np.where((obs>0).any(0),(obs>0).argmax(0),-1),t)
    np.testing.assert_array_equal(t0,obs[np.array([0,16,48,96])+limit].T)
    assert (np.diff(obs[limit:].astype('i4')>0,axis=0)&(obs[limit+1:]>0)).sum()==0
    pe=(t>=0).astype(float)
    a=dict(entry=pe,arrival=np.where(t>=0,t,np.nan),closure=live.astype(float),initial_size=w.sum(1),post_east_steps=x['stay'].astype(float)-1.*(t0[:,0]>0.))
    for j,step in enumerate([0,16,48,96]):
        name=str(step)
        a['east_'+name]=(t0[:,j]>0.).astype(float)
        a['density_'+name]=t0[:,j].astype(float)
        a['alive_'+name]=(n[:,j].sum(1)>0.).astype(float)
        a['failed_'+name]=pe-a['east_'+name]
        a['among_settlers_'+name]=np.where(t>=0,a['east_'+name],np.nan)
        a['among_closed_'+name]=np.where(t0[:,0]>0,a['east_'+name],np.nan)
    assert np.all(a['post_east_steps']>=0.)
    return a
def summary():
    plan0=get(BM5/'plan.json')
    inputs=plan0['design'];items=[];output=[];loc={}
    for i,r in enumerate(inputs):
        f=BM5/f'g{i:03d}.npz';b=get(f.with_suffix('.json'))
        assert b['sha']==sha(f) and b['design']==sha(BM5/'plan.json') and b['label']==r
        with np.load(f) as x:
            output.append(score(r,x,b))
        loc[r['block'],r['rule']]=i;items.append(b)
    arrays={k:np.stack([v[k] for v in output]) for k in output[0]}
    m=means(arrays);d=pd.concat([pd.DataFrame(inputs),m],axis=1)
    d['rep']=NREP
    d.to_csv(BM5/'cells.csv',index=False)
    effects=[]
    for rule,base in ([(k,'native') for k in PHASE if k!='native']+[('front','back'),('spaced','back'),('buffer','margin'),('balanced_buffer','balanced_margin'),('balanced','constant_strength'),('shore','balanced')]):
        block=[]
        for j in range(6):
            x,y=loc[j,rule],loc[j,base]
            assert items[x]['first']==items[y]['first']
            block.append((x,y))
        for k,v in arrays.items():
            dif=[]
            for j,(x,y) in enumerate(block):
                e=rowdiff(v[x],v[y])
                row=dict(rule=rule,against=base,measure=k,block=j,**e)
                effects.append(row);dif.append(e)
            mu=[d['delta'] for d in dif]
            se=[d['mcse'] for d in dif]
            effects.append(dict(rule=rule,against=base,measure=k,block=-1,n=sum(w['n'] for w in dif),delta=np.mean(mu),
                      mcse=np.linalg.norm(se)/6.,marginal1=np.mean([a['marginal1'] for a in dif]),marginal0=np.mean([a['marginal0'] for a in dif])))
    pd.DataFrame(effects).to_csv(BM5/'effects.csv',index=False)
    stats=dict(n=sum(a['n'] for a in items),steps=sum(a['n']*a['steps'] for a in items),actors=np.sum([a['actors'] for a in items],axis=0).tolist(),
        errors=np.max([a['peak'] for a in items],axis=0).tolist(),elapsed=sum(a['elapsed'] for a in items))
    put(BM5/'totals.json',stats)
    print(stats)
    print(d.groupby('rule')[['entry','east_0','east_16','east_48','east_96','alive_96','density_0','failed_96']].mean().round(4).to_string())
if __name__=='__main__':summary()
