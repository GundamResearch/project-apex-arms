"""BQ5 | Equal-key averages of all substitution orders."""
from resident import *
from window_scores import paired
from scipy.stats import t
from itertools import permutations
def shapley(v,blocks):
    # v maps subset codes to matched outcomes. Keep signed values per world.
    estimates=[]
    for path in permutations(blocks):
        anchor=0
        diffs={}
        for j in path:
            nxt=anchor|j
            diffs[j]=v[nxt]-v[anchor]
            anchor=nxt
        assert anchor==15
        estimates.append(np.stack([diffs[j] for j in blocks]))
    means=np.stack(estimates).mean(0)
    if np.max(abs(means.sum(0)-v[15]+v[0]))>1.e-7:raise ValueError('decomposition')
    return means
def linear(v,m):
    n=len(v)
    a=np.mean(v);s=np.std(v,ddof=1)/np.sqrt(n);r=t.isf(.025/m,n-1)*s
    return dict(estimate=a,mcse=s,low=a-r,high=a+r,family=m,n=n)
def load(g):
    folder=SITE/g
    fp=folder/'plan.json';plan=get(fp)
    assert plan['history']==RECENT and plan['config']==MODES
    sig=sha(fp);q={};records=[];logs=[];summaries=[];donors=[]
    for name in plan['labels']:
        first={};introduction={};body={}
        for i in range(0,plan['rep'],plan['width']):
            p=folder/f'prior_{name}_{i:04d}.npz';a=get(p.with_suffix('.json'))
            assert a['design']==sig and a['sha']==sha(p);donors.append(a)
            with np.load(p) as z:introduction[i]=z['start'].sum(1)[:,1:]
        for k,pol in product(plan['sets'],plan['arms']):
            pieces=[]
            for i in range(0,plan['rep'],plan['width']):
                p=folder/f'{name}_{i:04d}_{k:02d}_{pol}.npz';a=get(p.with_suffix('.json'))
                assert a['design']==sig and a['sha']==sha(p)
                assert a['subset']==k and a['arm']==pol and a['label']==name and a['offset']==i
                assert first.setdefault(i,a['founder'])==a['founder']
                with np.load(p) as z:pieces.append({r:z[r] for r in ('count','trend','initial','adult')})
                np.testing.assert_array_equal(introduction[i],pieces[-1]['count'][:,0,1:])
                logs.append(a)
            v={c:np.concatenate([h[c] for h in pieces]) for c in pieces[0]}
            n=v['count'];m=n[:,:,0].astype('f8')
            assert m.shape==(plan['rep'],265)
            y=v['initial']
            for bit,cols in [(0,['grazer.size','browser.size']),(1,[i+'.'+j for i in GUILDS[2:] for j in HG[1:]]),
                      (2,['rival.mass']),(3,['rival.'+k0 for k0 in AG[1:]])]:
                obs=y[:,[FIELDS[l] for l in cols]]
                np.testing.assert_array_equal(body.setdefault((bit,(k>>bit)&1),obs),obs)
            outcomes=dict(alive=(m[:,-1]>0).astype(float),early=(m[:,32]>0).astype(float),area=m[:,:-1].sum(1),
                final=m[:,-1],grazer=(n[:,-1,2]>0).astype(float),rival=(n[:,-1,1]>0).astype(float),browser=(n[:,-1,3]>0).astype(float))
            if name=='unchanged' and k>0:
                for t0,w in outcomes.items():np.testing.assert_array_equal(q[name,0,pol][t0],w)
            q[name,k,pol]=outcomes
            label=dict(history=name,subset=k,policy=pol)
            summaries.append(label|{a:float(z.mean()) for a,z in outcomes.items()}|dict(n=len(m),surviving=sum(outcomes['alive'])))
            for j,t0 in enumerate(OBSERVE):
                point=label|dict(update=t0)
                for h,c in enumerate(RECENT):
                    branch=c.split('.')[0]
                    a=v['trend'][:,j,h].astype('f8')
                    if branch!='food' and not c.endswith('.n'):
                        member=n[:,t0,GUILDS.index(branch)]
                        a=a[member>0]/member[member>0]
                    point[c]=np.mean(a) if len(a) else np.nan
                records.append(point)
    meta=dict(count=len(logs)*plan['width'],world_steps=sum(z['steps']*z['n'] for z in logs),
        preparation=len(donors)*plan['width'],prior_steps=sum(z['duration']*plan['width'] for z in donors),
        breeders=np.sum([z['breeders'] for z in logs],0).astype('int64').tolist(),
        preparation_breeders=np.sum([z['breeders'] for z in donors],0).astype('int64').tolist(),
        peak_error=np.max([z['max_err'] for z in (logs+donors)],axis=0).tolist(),
        seconds=sum(z['gpu_s'] for z in logs),keys=plan['rep'],histories=len(plan['labels']))
    meta['trials']=sum(meta['breeders'][:2])*24;meta['pre_trials']=sum(meta['preparation_breeders'][:2])*24
    put(folder/'summary.json',meta)
    pd.DataFrame(records).to_csv(folder/'exposure.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    pd.DataFrame(summaries).to_csv(folder/'means.csv',index=False)
    print(meta)
    return q,plan
def score(g):
    x,p=load(g)
    path=SITE/g
    out=[];ends=[];simple=[]
    n=len(p['labels'])
    for label in p['labels']:
        for code in p['sets']:
            a=x[label,code,'whole']['alive'];b=x[label,code,'never']['alive']
            simple.append(dict(history=label,subset=code,enabled=a.mean(),silent=b.mean())|paired(a,b,n*len(p['sets'])))
        for outcome in ('alive','area','early','final'):
            for k in ('whole','never','contrast'):
                if k=='contrast':
                    y={v:x[label,v,'whole'][outcome]-x[label,v,'never'][outcome] for v in p['sets']}
                else:y={v:x[label,v,k][outcome] for v in p['sets']}
                effect=y[15]-y[0]
                row=dict(history=label,key=outcome,policy=k)
                z=row|dict(adapted=y[15].mean(),naive=y[0].mean())|linear(effect,n*12)
                if outcome in ('alive','early') and k!='contrast':z.update(paired(y[15],y[0],n*4))
                ends.append(z)
                for blocks,cats in [([3,12],['herbivores','rivals'])]+([([1,2,4,8],ATTR)] if g=='main' else []):
                    values=shapley(y,blocks)
                    for j,c in enumerate(cats):
                        out.append(row|dict(assignment=c,parts=len(cats))|linear(values[j],(36 if g=='main' else n*24)))
    tab=pd.DataFrame(out);e=pd.DataFrame(ends);s=pd.DataFrame(simple)
    tab.to_csv(path/'shapley.csv',index=False);e.to_csv(path/'pairs.csv',index=False)
    s.to_csv(path/'policies.csv',index=False)
    print(e.query("key=='alive' and policy=='whole'")[['history','naive','adapted','estimate','low','high']].round(4).to_string(index=False))
    if g=='main':print(tab.query("key=='alive'").round(5).to_string(index=False))
    return x
if __name__=='__main__':score('main');score('robust')
