"""BX4 scored by paired world key. First-use null and independent budget invariants."""
from handling_panel import *
from resident_score import linear
from window_scores import paired
from scipy.stats import t
import sys
OUTCOMES=['persistence','cumulative','last_allocation','selected_allocation','length_change']
def read(g,j,book,sig,policy):
    h=book['cells'][j]
    pieces=[];metadata=[]
    for off in range(0,book['n'],book['width']):
        file=checkpoint(g,j,policy,off)
        m=get(file.with_suffix('.json'))
        assert sha(file)==m['sha'] and m['design']==sig and m['cell']==j and m['policy']==policy and m['key']==off
        assert m['seed']==SEED+int(h['block'])*100000+off
        with np.load(file) as a:pieces.append({k:a[k] for k in a})
        metadata.append(m)
    z={k:np.concatenate([x[k] for x in pieces]) for k in pieces[0]}
    assert len(z['end'])==book['n']
    return z,metadata
def safeavg(x):
    good=np.isfinite(x)
    return float(x[good].mean()) if good.any() else np.nan
def div(x,y):
    return np.divide(x,y,out=np.zeros_like(x+y,dtype='f8'),where=y>0.)
def measures(z):
    end=z['terminal'].sum(1);success=(end[:,0]>0.)
    H=z['history'][:,:,0].astype('f8')
    l0=div(H[:,0,14],H[:,0,17])
    last=H[:,-1,17]>0
    exposure=z['fate'][:,0,7].astype('f8')
    outcomes=dict(persistence=success*1.,cumulative=exposure,last_allocation=z['end'][:,26],
        selected_allocation=z['contributions'][:,26,1],length_change=np.where(last,div(H[:,-1,14],H[:,-1,17])-l0,0.))
    assert list(outcomes)==OUTCOMES
    h=z['claims'][:,0]
    assert np.array_equal(h[:,17],exposure)
    assert np.array_equal(h[:,8]>0.,z['first'][:,0]<264)
    for u in outcomes.values():assert np.isfinite(u).all()
    profile={k:v.mean() for k,v in outcomes.items()}
    changes=z['contributions']
    err=max(abs(changes[...,:5].sum(-1)-changes[...,5]).max(),abs(z['end']-z['start']-changes[...,5]).max())
    assert err<1.e-9
    total=exposure.sum()
    e0=H[:,0];ee=H[:,-1]
    profile.update(alive=success.sum(),exposed=last.sum(),n=len(last),closure=err,initial_allocation=z['start'][:,26].mean(),
        active=(h[:,8]>0).mean(),repeated=(h[:,8]>=10).mean(),early=(z['first'][:,0]<32).mean(),
        deployed_per_24=h[:,8].sum()/total,qualified_per_24=h[:,6].sum()/total,offered_per_24=h[:,1].sum()/total,
        protected=h[:,9].sum()/total,unrecovered=h[:,13].sum()/total,actual_fraction=h[:,9].sum()/max(1.e-8,h[:,0].sum()),
        injury=h[:,10].sum()/total,work=h[:,11].sum()/total,effort=h[:,12].sum()/max(1.,h[:,8].sum()),
        ever_possible=(h[:,6]>0).mean(),break_even_initial=(e0[:,6]>0.).mean(),last_possible=(ee[:,6]>0.).mean(),
        share_qualified=ee[:,6].sum()/max(1.e-8,ee[:,1].sum()),intention_end=z['end'][:,27].mean(),
        ratio_survivors=safeavg(z['end'][success,26]),shifted=div(ee[:,15],ee[:,17]).mean(),
        surviving_rival=(end[:,1]>0).mean(),surviving_small=(end[:,2]>0).mean(),surviving_large=(end[:,3]>0).mean(),
        extant_carrion=safeavg(z['end'][success,25]))
    for k in ('mass','arm','flex','grip','arc','head','neck','crown','girth','tail','prefer','detour','persist','learn','retain','allocation','participation'):
        if k not in GP:continue
        b=GP.index(k)
        profile['last_'+k]=z['end'][:,b].mean()
        profile['extant_'+k]=safeavg(z['end'][success,b])
        profile['sel_'+k]=changes[:,b,1].mean()
    return outcomes,profile
def analyze(g,n=None,jmax=None,write=True):
    folder=BURDEN/g;f=folder/'plan.json'
    plan=get(f);sig=sha(f)
    if plan!=json.loads(json.dumps(design(g))):raise ValueError('Panel table or solver input changed')
    if n is not None:
        assert n%plan['width']==0 and not write
        plan['n']=n
    family=len(plan['cells'])*5
    rows=[];contrast=[];curves=[];flux=[];log=[];no_op=0;maxerr=0.;charges=0
    for j,h in enumerate(plan['cells'][:jmax]):
        label=dict(cell=j,scope=h['scope'],name=h['name'],rom=h['rom'])
        numbers={};blocks={}
        for policy in POLICY:
            z,m=read(g,j,plan,sig,policy);log+=m
            data,profile=measures(z);numbers[policy]=data;blocks[policy]=z
            maxerr=max(maxerr,profile['closure']);charges+=int(z['claims'][:,0,8].sum())
            rows.append(label|dict(policy=policy)|profile)
            for age,step in enumerate(HISTORY):
                l=z['history'][:,age,0].astype('f8');u=l[:,17]
                H=float(u.sum())
                k=label|dict(policy=policy,step=step,alive=(u>0).sum(),n=u.mean(),experienced=(l[:,8]>0).mean(),
                    possible=(l[:,6]>0).mean(),unrounded=safeavg(z['decision'][:,age,0][u>0]),available=(l[:,3]>0).mean())
                k.update({key:l[:,i].sum()/H if H>0. else np.nan for i,key in enumerate(FIELDS_H[:-1])})
                curves.append(k)
            for i,k in enumerate(GP):
                flux.append(label|dict(policy=policy,coordinate=k)|dict(zip(TXNAMES,z['contributions'][:,i].mean(0))))
        x,y=blocks['enabled'],blocks['blocked']
        for field in ['start','start_sd','opening']:
            np.testing.assert_array_equal(x[field],y[field])
        active=x['first'][:,0]<264;no_op+=int(sum(~active))
        if h['threat']==0. or h['alternative']==1.:assert not active.any()
        # In the inactive treatment, the unconsumed access switch can never change a stochastic branch.
        for k in x:
            np.testing.assert_array_equal(x[k][~active],y[k][~active])
        for k in OUTCOMES:
            a=numbers['enabled'][k];b=numbers['blocked'][k]
            record=label|dict(outcome=k,on=a.mean(),off=b.mean(),better=int((a>b).sum()),worse=int((a<b).sum()),
                same=int((a==b).sum()),interacted=int(active.sum()))|linear(a-b,family)
            if k=='persistence':record.update(paired(a,b,family))
            contrast.append(record)
    b=pd.DataFrame(rows);v=pd.DataFrame(contrast)
    if write:
        b.to_csv(folder/'means.csv',index=False)
        v.to_csv(folder/'effects.csv',index=False)
        pd.DataFrame(curves).to_csv(folder/'path.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
        pd.DataFrame(flux).to_csv(folder/'account.csv',index=False)
        n=int(b.n.sum());b0=np.sum([m['breeders'] for m in log],axis=0).astype('i8')
        record=dict(worlds=n,pairs=n//2,cells=len(rows),steps=264*n,predator_opportunities=24*int(b0[0]+b0[1]),
            consumers=b0.tolist(),verified_unaffected=no_op,protected_events=charges,seconds=sum(m['seconds'] for m in log),
            budget_error=max(m['harvest_error'] for m in log),ledger=np.max([m['max_err'] for m in log],0).tolist(),
            transmission=maxerr)
        print(g,record,flush=True)
        put(folder/'account.json',record)
    return b,v
def table_view(b,v):
    a=v.pivot_table(index=['cell','scope','name','rom'],columns='outcome',values='estimate').reset_index()
    a['active']=b[b.policy=='enabled'].active.values
    print(a.round(5).to_string(index=False),flush=True)
if __name__=='__main__':
    for g in ['primary','sensitivity']:
        b,v=analyze(g)
        if g=='primary':table_view(b,v)
        else:table_view(b[b.rom==1.5],v[v.rom==1.5])
        if 'primary' in sys.argv:break
