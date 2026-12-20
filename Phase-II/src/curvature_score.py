"""AO. Evaluate the five forward questions with patch-level contrasts."""
from curvature_trial import *
from probe_trial import se,mean
from scipy.stats import norm
def describe(x,prefix=''):
    a=float(mean(x));e=float(se(x))
    return {prefix+k:v for k,v in zip(['mean','se','lo','hi'],[a,e,a-1.96*e,a+1.96*e])}
def compare(lo,hi,k1,k2):
    return dict(log_cross=int(lo['x']<0.<hi['x'] or hi['x']<0.<lo['x']),
        kg_cross=int(lo['kg']<M0<hi['kg'] or hi['kg']<M0<lo['kg']),
        log_clear=int(lo['x']+1.96*lo['se']<0.<hi['x']-1.96*hi['se'] or hi['x']+1.96*hi['se']<0.<lo['x']-1.96*lo['se']),
        kg_clear=int(lo['kg']+1.96*lo['se_kg']<M0<hi['kg']-1.96*hi['se_kg'] or hi['kg']+1.96*hi['se_kg']<M0<lo['kg']-1.96*lo['se_kg']))
def factorial(y,step):
    rows=[]
    for key,index in [('x',1),('h',2),('z',3),('kg',MEAS.index('relative_kg')),('N',0),('stock',MEAS.index('large_stock'))]:
        x=y[:,:4,index]*(M0 if key=='kg' else 1.)
        # (--,++, -+, +-). Effects are for moving from + toward -.
        u=x[np.isfinite(x).all(1)&(y[:,:4,0]>0).all(1)]
        a,b,c,d=u.T
        reach=.5*((c-b)+(a-d));control=.5*((d-b)+(a-c))
        both=a-b;interaction=a+b-c-d
        np.testing.assert_allclose(reach+control,both,atol=1.e-10)
        rows.append(dict(step=step,outcome=key,n=len(u),**describe(reach,'reach_'),**describe(control,'control_'),**describe(both,'total_'),
            **describe(interaction,'interaction_'),**describe(control-2.*reach,'control_minus_twice_reach_'),
            **describe(control+2.*reach,'control_plus_twice_reach_')))
    return rows
def summarise(i,c,y,cost,g):
    rows=[];pairs=[];effects=[]
    assert y.shape==(c.n,len(c.arms()),len(STEPS),len(MEAS))
    if c.k>0:assert abs(g-g[0]).max()<1.e-11
    for j,step in enumerate(STEPS):
        info=dict(case=i,**c.tag(),step=step)
        group=[]
        for k,arm in enumerate(c.arms()):
            a=y[:,k,j];live=a[:,0]>0.;x=a[live,1];kg=a[live,MEAS.index('relative_kg')]*M0
            assert np.isfinite(a[live]).all()
            row=dict(**info,arm=arm,gx=g[k,0],gh=g[k,1],gz=g[k,2],survive=int(live.sum()),mean_N=a[:,0].mean(),larger=int((x>0).sum()),
                larger_kg=int((kg>M0).sum()),se=se(x),se_kg=se(kg),updates=int(cost[:,k,0].sum()) if step==STEPS[-1] else 0,
                work=int(cost[:,k,1].sum()) if step==STEPS[-1] else 0)
            for l,m in enumerate(MEAS[1:]):row[m]=mean(a[live,l+1])
            for p in [5,25,50,75,95]:row['x'+str(p)]=float(np.percentile(x,p)) if len(x) else np.nan
            row['kg']=mean(kg)
            rows.append(row);group.append(row)
        # Main minus minus plus. Two calibrated probes use original up minus down.
        # Discrete skew uses high minus low. Preserve all labels explicitly.
        k1,k2=((1,0) if c.family in ('close','two','skew') else (0,1))
        a,b=group[k1],group[k2]
        live=(y[:,k1,j,0]>0)&(y[:,k2,j,0]>0)
        x=y[live,k1,j,1];z=y[live,k2,j,1];diff=x-z
        dk=(y[live,k1,j,5]-y[live,k2,j,5])*M0
        pairs.append(dict(**info,first=a['arm'],second=b['arm'],g_a=g[k1,0],g_b=g[k2,0],a=a['x'],b=b['x'],gap=a['x']-b['x'],
             a_kg=a['kg'],b_kg=b['kg'],kg_gap=a['kg']-b['kg'],se_a=a['se'],se_b=b['se'],se_akg=a['se_kg'],se_bkg=b['se_kg'],
             survive_a=a['survive'],survive_b=b['survive'],joint=len(diff),positive=int((diff>0).sum()),opposed_pairs=int(((x>0)&(z<0)).sum()),
             a_above=int(a['x']>0.),a_kg_above=int(a['kg']>M0),retained=int(len(diff)>=.9*c.n),**compare(a,b,k1,k2),
             **describe(diff,'paired_'),**describe(dk,'paired_kg_')))
        if c.family=='main':effects.extend(factorial(y[:,:,j],step))
    return rows,pairs,effects
def specimen_audit():
    rows=[]
    for b in range(0,settings()[0].n,UNIT):
        p,j=path(0,b);assert sha(p)==get(j)['sha']
        with np.load(p) as u:
            v=u['values'][:,:,-1].reshape(-1,len(MEAS));offset=u['offset'];bodies=u['bodies']
            assert offset[-1]==len(bodies) and np.array_equal(np.diff(offset),v[:,0])
            for i,x in enumerate(v):
                if x[0]==0:continue
                t=bodies[offset[i]:offset[i+1]]
                err=max(abs(t.mean(0)-x[1:4]))
                ekg=abs(np.exp(t[:,0]).mean()-x[5])
                assert max(err,ekg)<2.e-11
                rows.append(dict(rep=b+i//5,arm=settings()[0].arms()[i%5],N=len(t),x=x[1],h=x[2],z=x[3],kg=M0*x[5],
                    sd=x[4],edge=x[MEAS.index('edge')],mean_error=err,kg_error=ekg*M0))
    t=pd.DataFrame(rows)
    t.to_csv(DEST/'patches.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    return dict(saved=int(t.N.sum()),mean_err=float(t.mean_error.max()),kg_err=float(t.kg_error.max()))
def score():
    rows=[];pairs=[];effects=[]
    for i,c in enumerate(settings()):
        y,cost,g=read(i)
        a,b,d=summarise(i,c,y,cost,g)
        rows.extend(a);pairs.extend(b);effects.extend(d)
    a,b,e=map(pd.DataFrame,(rows,pairs,effects))
    a.to_csv(DEST/'summary.csv',index=False)
    b.to_csv(DEST/'contrasts.csv',index=False)
    e.to_csv(DEST/'factorial.csv',index=False)
    n=STEPS[-1];v=b[b.step==n].set_index('case')
    main=v.loc[0]
    w=e[(e.step==n)&(e.outcome=='x')].iloc[0]
    u=v[v.world>=0].copy()
    u['positive_eligible']=(u.gap>0)&(u.retained==1)
    u['log_eligible']=(u.log_cross==1)&(u.retained==1)
    u['kg_eligible']=(u.kg_cross==1)&(u.retained==1)
    u['positive_clear']=(u.paired_lo>0)&(u.retained==1)
    t=u.groupby('family').agg(worlds=('world','size'),eligible=('retained','sum'),positive=('positive_eligible','sum'),clear=('positive_clear','sum'),
         log=('log_eligible','sum'),arithmetic=('kg_eligible','sum'),gap=('gap','mean'),median=('gap','median'))
    t.to_csv(DEST/'transfer.csv')
    l=v.query("family=='length'")
    mask=v.query("family=='mask' and mask=='100'").iloc[0]
    target=v[v.family.isin(['close','two'])]
    r=dict(AO1=bool(main.gap>.025 and main.log_cross and main.kg_cross and min(main.survive_a,main.survive_b)>.9*main.n),
        AO2_stage=bool(abs(w.control_mean)>2*abs(w.reach_mean)),AO2_mass=bool(abs(mask.gap)<=.5*abs(main.gap)),
        AO3=bool(t.loc['fixed','positive']>=24),AO4=bool(l.gap.abs().max()<.5*abs(main.gap)),
        AO5=bool((target.log_cross*target.kg_cross).min()==1),
        branches=int(a[a.step==n].n.sum()),work=int(a.work.sum()),updates=int(a.updates.sum()),
        **specimen_audit())
    assert r['branches']==get(DEST/'plan.json')['planned']
    put(DEST/'decisions.json',r)
    print(v[v.world==-1][['family','f','n','k','eta','mask','a','b','gap','a_kg','b_kg','paired_se','joint']].round(5).to_string())
    print(r);print(t);print(w.to_dict())
if __name__=='__main__':score()
