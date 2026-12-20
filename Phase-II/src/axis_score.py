"""CF2. Inference for whole-world effects at the 'shoulder task' intervention."""
from axis_panel import *
from interference_score import pooled
from resident_score import linear
import os,pandas as pd
def contrasts_cf(q):
    f=q['F1']-q['F0'];r=q['R1']-q['R0'];m=q['M1']-q['R0']
    x=r-f;y=q['R1']-q['M1'];z=m-f
    np.testing.assert_allclose(y+z,x,atol=2.e-10,rtol=1.e-12)
    return dict(fixed=f,free=r,masked=m,replication=x,movement=y,additional=z)
def read_cf(j,w,plan,sig,n):
    c=plan['cells'][j];data=[];meta=[]
    assert n%plan['width']==0 and n<=c['n']
    for off in range(0,n,plan['width']):
        f=file_cf(j,off,w);m=get(f.with_suffix('.json'));assert m['design']==sig and sha(f)==m['sha']
        assert m['cell']==j and m['state']==w and m['regime']==c['model']
        with np.load(f) as z:x={k:z[k] for k in z.files}
        expected_cf(m,c['states'][w],x,plan['width'],off,w)
        data.append(x);meta.append(m)
    return {k:np.concatenate([u[k] for u in data],0) for k in data[0]},meta
def cells_cf(z):
    measures={k[4:]:{w:v[k] for w,v in z.items()} for k in z['F0'] if k.startswith('out_')}
    equal=0
    for q in TRIALS:
        for k in ['opening','start','start_sd']:
            np.testing.assert_array_equal(z['F0'][k][:,:27],z[q][k][:,:27])
        if q[0]!='F':
            for k in ['opening','start','start_sd']:np.testing.assert_array_equal(z['R0'][k],z[q][k])
        if q in ('F1','R1'):
            off=q[0]+'0'
            mask=z[q]['first'][:,0]==264
            for k,x in z[q].items():np.testing.assert_array_equal(x[mask],z[off][k][mask])
            equal+=mask.sum()
    level={k:contrasts_cf(v) for k,v in measures.items()}
    for contrast in level['selected_allocation']:
        value=sum(level['shaft_'+j][contrast] for j in TXNAMES[:5])
        np.testing.assert_allclose(value,level['shaft_total'][contrast],atol=1.e-9)
        np.testing.assert_allclose(value,level['last_allocation'][contrast],atol=1.e-9)
    return measures,level,equal
def score_cf(n=None,write=True,nd=None):
    if n is not None or nd is not None:assert not write
    f=BASE_CF/'design.json';plan=get(f);sig=sha(f)
    assert plan==json.loads(json.dumps(design_cf()))
    cache={};meta=[];equal=0;rows=[];measure=[];full=[];tests=[];secondary=[];price=[];state2=[]
    for d in plan['cells'][:nd]:
        j=d['index'];name=d['model'];deg=int(round(d['rom']*40.))
        z={}
        for q in TRIALS:
            z[q],m=read_cf(j,q,plan,sig,d['n'] if n is None else n);meta+=m
        outcomes,table,noop=cells_cf(z)
        equal+=int(noop)
        tag=dict(cell=j,model=name,angle=deg,menu=d['code'],block=d['block'])
        for q,u in z.items():
            summary=tag|dict(state=q,n=len(u['end']),present=int(u['out_persistence'].sum()),
                sd_mm=u['out_last_allocation'].std(ddof=1),sd_axis=u['out_last_axis'].std(ddof=1))
            summary.update({k:v[q].mean() for k,v in outcomes.items()});rows.append(summary)
            for col,trait in enumerate(GENE_NAMES):
                p=u['contributions'][:,col,:]
                price.append(tag|dict(state=q,gene=trait)|dict(zip(TXNAMES,p.mean(0))))
        for k,v in table.items():
            for m,a in v.items():
                measure.append(tag|dict(outcome=k,comparison=m)|linear(a,1))
        cache.setdefault((name,deg),[]).append((table,{k:u['out_last_allocation'] for k,u in z.items()}))
    for (name,deg),pair in cache.items():
        if len(pair)<2:continue
        assert len(pair)==2
        record=dict(model=name,angle=deg)
        for k,v in pair[0][0].items():
            for m in v:
                tag=record|dict(outcome=k,comparison=m)
                ab=[w[0][k][m] for w in pair]
                full.append(tag|pooled(ab,1))
                if deg==70:
                    if k=='selected_allocation' and m in ['fixed','free','replication','movement']:tests.append(tag|pooled(ab,8))
                    if k in ['persistence','last_allocation'] and m in ['replication','movement']:secondary.append(tag|pooled(ab,8))
        for q in TRIALS:
            x=np.concatenate([w[1][q] for w in pair])
            state2.append(record|dict(state=q,mean=x.mean(),sd=x.std(ddof=1),n=len(x),mean_abs=np.abs(x).mean(),
                frac_negative=(x<0.).mean(),over_ten=(x>=10.).mean(),under_negative_ten=(x<=-10.).mean()))
    breeders=np.sum([m['breeders'] for m in meta],0)
    worlds=sum(m['n'] for m in meta)
    audit=dict(worlds=worlds,matched_keys=worlds//len(TRIALS),updates=worlds*264,consumers=breeders.tolist(),
       predator_turns=int(breeders[:2].sum())*24,checks_no_effect=equal,charge=max(m['harvest_error'] for m in meta),
       transfer=max(m['market_error'] for m in meta),transmission=max(max(m['checks'].values()) for m in meta),
       ledger=np.max([m['max_err'] for m in meta],0).tolist(),elapsed_jobs=sum(m['seconds'] for m in meta))
    if write:
        assert len(tests)==len(secondary)==8
        assert audit['matched_keys']==65536
        put(BASE_CF/'audit.json',audit)
        for key,x in dict(means=rows,by_menu=measure,pooled=full,primary=tests,secondary=secondary,price=price,variability=state2).items():
            pd.DataFrame(x).to_csv(BASE_CF/(key+'.csv'),index=False)
    print(audit,flush=True)
    for results in [tests,secondary]:print(pd.DataFrame(results).round(6).to_string(index=False),flush=True)
    return pd.DataFrame(full)
if __name__=='__main__':score_cf()
