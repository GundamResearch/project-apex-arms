"""CA4. Preserve whole world keys in two-way and three-way intervention contrasts."""
from motor_panel import *
import handling_score as hs
from resident_score import linear
from window_scores import paired
from itertools import product
def load_cell(g,j,mode,policy,recipe0,d,sig):
    c=cell(recipe0,mode)
    groups=[];log=[]
    for off in range(0,d['n'],d['width']):
        f=filename(g,j,mode,policy,off)
        m=get(f.with_suffix('.json'))
        assert m['cell']==j and m['mode']==mode and m['policy']==policy and m['key']==off
        assert m['sha']==sha(f) and m['design']==sig
        with np.load(f) as a:x={k:a[k] for k in a}
        check(m,c,x,d['width'],off)
        groups.append(x);log.append(m)
    z={k:np.concatenate([x[k] for x in groups]) for k in groups[0]}
    assert len(z['end'])==d['n']
    return z,log
def profile(z):
    outcomes,m=hs.measures(z)
    for key in ('intention_end','last_participation','extant_participation','sel_participation'):m.pop(key,None)
    h=z['claims'][:,0];l=z['history'][:,-1,0].astype('f8')
    success=outcomes['persistence']>0.
    tilt=z['end'][:,27];yc=z['contributions'][:,27,1]
    outcomes.update(last_axis=tilt,selected_axis=yc,used=(h[:,8]>0.)*1.,possible=(h[:,6]>0.)*1.,
       retained=hs.div(h[:,9],h[:,0]),recoverable=hs.div(h[:,7],h[:,0]),
       expressed_axis=hs.div(l[:,16],l[:,17]),expression=hs.div(l[:,15],l[:,17]),
       final_ability=(l[:,6]>0.)*1.,
       food=hs.div(h[:,9],h[:,17]),exposure=hs.div(h[:,3],h[:,17]))
    # Preserve work and injury separately, with no assumption of exchangeability between them.
    outcomes.update(work_rate=hs.div(h[:,11],h[:,17]),injury_rate=hs.div(h[:,10],h[:,17]))
    assert all(np.isfinite(v).all() for v in outcomes.values())
    m.update({k:v.mean() for k,v in outcomes.items()})
    m.update(extant_axis=hs.safeavg(tilt[success]),sel_axis=yc.mean(),initial_axis=z['start'][:,27].mean(),
        active_exposure=(h[:,3]>0).mean(),native_axis=hs.safeavg(hs.div(l[:,16],l[:,17])[l[:,17]>0]))
    return outcomes,m
def runscore(g,n=None,jmax=None,write=True):
    folder=AREA/g;f=folder/'design.json';sig=sha(f);plan=get(f)
    assert plan==json.loads(json.dumps(design(g)))
    if n is not None:
        assert n%plan['width']==0 and not write
        plan['n']=n
    if jmax is not None:assert not write
    family=2*len(plan['heads'])
    raw=[];effects=[];primary=[];curves=[];flux=[];supp=[];log=[]
    no_op=0;maxerr=0.;charges=0
    for j,h in enumerate(plan['heads'][:jmax]):
        tag=dict(cell=j,name=h['name'],rom=h['rom'],scope=h['scope'],key=h['block'])
        bymode={};v={}
        for mode in MODES:
            blocks={};numbers={}
            for p in POLICIES:
                label=tag|dict(mode=mode,policy=p)
                z,m=load_cell(g,j,mode,p,h,plan,sig);log+=m
                data,aux=profile(z);numbers[p]=data;blocks[p]=z
                maxerr=max(maxerr,aux['closure']);charges+=int(z['claims'][:,0,8].sum())
                raw.append(label|aux)
                for it,step in enumerate(HISTORY):
                    l=z['history'][:,it,0].astype('f8');u=l[:,17]
                    H=float(u.sum())
                    entry=label|dict(step=step,alive=(u>0).sum(),mean_n=u.mean(),applied=(l[:,8]>0).mean(),
                         possible=(l[:,6]>0).mean(),exposed=(l[:,3]>0).mean())
                    entry.update({k:l[:,a].sum()/H if H>0. else np.nan for a,k in enumerate(LOG_FIELDS[:-1])})
                    curves.append(entry)
                for i,k in enumerate(GENE_NAMES):
                    flux.append(label|dict(coordinate=k)|dict(zip(TXNAMES,z['contributions'][:,i].mean(0))))
            x,y=blocks['enabled'],blocks['blocked']
            for k in ['start','start_sd','opening']:np.testing.assert_array_equal(x[k],y[k])
            active=x['first'][:,0]<264
            no_op+=int((~active).sum())
            if h['alternative']==1. or h['threat']==0.:assert not active.any()
            for k in x:np.testing.assert_array_equal(x[k][~active],y[k][~active])
            nd=len(data);m2=len(plan['heads'])*nd*len(MODES)
            bymode[mode]=numbers
            v[mode]={}
            for k in data:
                a=numbers['enabled'][k];b=numbers['blocked'][k]
                v[mode][k]=a-b
                record=tag|dict(mode=mode,outcome=k,on=a.mean(),off=b.mean(),better=int((a>b).sum()),worse=int((a<b).sum()),
                     same=int((a==b).sum()),uses=int(active.sum()))|linear(a-b,m2)
                if k=='persistence':record.update(paired(a,b,m2))
                effects.append(record)
        for k,single in [('selected_allocation','shaft'),('selected_axis','turn')]:
            u=v['both'][k];w=v[single][k]
            primary.append(tag|dict(outcome=k,alone=w.mean(),joint=u.mean())|linear(u-w,family))
        for k in data:
            for p in POLICIES+['difference']:
                a,b,c,d=[v[q][k] if p=='difference' else bymode[q][p][k] for q in MODES]
                val=d-b-c+a
                supp.append(tag|dict(policy=p,outcome=k,neither=a.mean(),shaft=b.mean(),turn=c.mean(),both=d.mean())|
                            linear(val,len(plan['heads'])*3*nd))
    b=pd.DataFrame(raw);q=pd.DataFrame(primary);r=pd.DataFrame(effects)
    if write:
        b.to_csv(folder/'means.csv',index=False)
        q.to_csv(folder/'interactions.csv',index=False)
        r.to_csv(folder/'effects.csv',index=False)
        pd.DataFrame(supp).to_csv(folder/'factorial.csv',index=False)
        pd.DataFrame(curves).to_csv(folder/'path.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
        pd.DataFrame(flux).to_csv(folder/'account.csv',index=False)
        n=int(b.n.sum());b0=np.sum([m['breeders'] for m in log],axis=0).astype('i8')
        record=dict(worlds=n,pairs=n//2,blocks=n//8,cells=len(raw),steps=264*n,predator_opportunities=24*int(b0[0]+b0[1]),
            consumers=b0.tolist(),verified_unaffected=no_op,protected_events=charges,seconds=sum(m['seconds'] for m in log),
            budget_error=max(m['harvest_error'] for m in log),ledger=np.max([m['max_err'] for m in log],0).tolist(),
            transmission=maxerr)
        print(g,record,flush=True)
        put(folder/'account.json',record)
    return q,r,b
if __name__=='__main__':
    for g in sys.argv[1:] or ('main','stress'):
        x,y,z=runscore(g)
        print(x.round(5).to_string(index=False),flush=True)
