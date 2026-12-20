"""CI. Fit audit, descriptive cutoff sensitivity, within-fish vs between-fish, clustering."""
from acara import *
from scipy.stats import t
from acara_quadrature import run_ci2
# Published estimates are shown at printed precision to make discrepancies explicit.
TARGETS={'speed':{'L':(.694,.601,1.154),'A':(2.136,.713,2.997),'U':(.633,1.232,.513),'AU':(-2.718,.792,-3.431)},
  'time':{'D':(.197,.028,7.139),'V':(-.236,.033,-7.399),'A':(.053,.033,1.664)}}
def wald(model,terms):
    v=np.array([float(x in terms) for x in model.names])
    mu=v@model.beta;sd=np.sqrt(v@model.covariance@v)
    return dict(coef=mu,se=sd,lo=mu-1.96*sd,hi=mu+1.96*sd)
def original(d,q,z):
    models=[];coefs=[]
    for name,cls,grid,sub in [('speed',Gaussian,G1,q),('time',Gamma,G2,z)]:
        estimates=[]
        for rank,(form,(objective,diff)) in enumerate(grid.items(),1):
            model=cls(sub,form).fit()
            if cls==Gamma:model.sem()
            actual=model.result['aicc'];estimates.append(actual)
            rep=gradient_check(model,model.solution+.02)
            alternate=model.direct(model.solution)
            gap=abs(alternate-model.likelihood)
            assert rep<2.e-6 and gap<1.e-5
            assert model.gradient<5.e-5 and model.result['restart_gap']<5.e-6
            if cls==Gamma:assert model.min_information>0. and model.hess_error<1.e-3
            m=dict(metric=name,rank=rank,target=objective,reported_delta=diff,delta=actual-estimates[0],
                   difference=actual-objective,delta_error=actual-estimates[0]-diff,
                   matches_round=int(round(actual,1)==objective),audit_gradient=rep,eval_error=gap,
                   hessian_error=model.hess_error if cls==Gamma else '',min_information=model.min_information if cls==Gamma else '')
            models.append(m|model.result)
            if rank==1:
                for k,(y,e,stat) in TARGETS[name].items():
                    v,s=coefficients(model)[k]
                    coefs.append(dict(metric=name,term=k,coef=v,se=s,test=v/s,source=y,source_se=e,source_test=stat,
                        diff_coef=v-y,diff_se=s-e,diff_test=v/s-stat))
                    assert abs(v-y)<.001 and abs(s-e)<.0013 and abs(v/s-stat)<.001
        assert all(np.diff(estimates)>0.)
    dump(FISH/'candidates.csv',models)
    dump(FISH/'audit_terms.csv',coefs)
    return models,coefs
def split_features(q):
    A=q.Prey_escape_angle_deg
    B=q.groupby(ID).Prey_escape_angle_deg.transform('mean')
    return {'B':((B-A.mean())/A.std()).values,'W':((A-B)/A.std()).values}
def estimate_speed(q):
    out=[]
    for method,form,custom in [('ML','A U AU',None),('REML','A U AU',None),
                         ('Mundlak','B W U BU WU',split_features(q)),('time','T B W U BU WU BT WT TU BTU WTU',split_features(q))]:
        a=Gaussian(q,form,custom=custom,reml=method=='REML').fit()
        for i,k in enumerate(a.names):
            out.append(dict(method=method,name=k,formula=form)|wald(a,[k]))
        for k in (['B','W'] if custom else ['A']):
            out.append(dict(method=method,name=k+'_in_U',formula=form)|wald(a,[k,k+'U']))
    dump(FISH/'approach.csv',out)
    return out
def time_model(model,term='U'):
    r=wald(model,[term])
    return r|dict(ratio=np.exp(r['coef']),ratio_low=np.exp(r['lo']),ratio_high=np.exp(r['hi']),
                   min_information=model.min_information,gradient=model.gradient)
def timing(d,q):
    rows=[]
    for scope,x in [('toward',q),('all',d[d.Capture_Latency.notna()])]:
        for c in (5,10,20,60,1.e8):
            y=x[x.Capture_Latency<c]
            j=Gaussian(y,'A U AU').fit()
            for base,control in [('','U'),('V A','V A U')]:
                a=Gamma(y,base).fit()
                b=Gamma(y,control).fit().sem()
                assert b.min_information>0. and b.gradient<1.e-4
                n=y.groupby('Treatment').size().to_dict()
                rows.append(dict(scope=scope,cut=c if c<1.e7 else 'none',form=control,n=len(y),p=n['P'],u=n['U'],
                   fish=y[ID].nunique(),aicc_change=b.result['aicc']-a.result['aicc'],speed_AU=wald(j,['AU'])['coef'],
                   speed_AU_se=wald(j,['AU'])['se'])|time_model(b))
    dump(FISH/'cutoff.csv',rows)
    return rows
def leverage(q,z):
    rows=[]
    for category in [ID,'Group']:
        for omit in sorted(q[category].unique()):
            s=q[q[category]!=omit];t=z[z[category]!=omit]
            a=Gaussian(s,'A U AU',standard=q).fit()
            r=wald(a,['AU'])
            b=Gamma(t,'U',standard=z).fit().sem()
            v=Gamma(t,'V A U',standard=z).fit().sem()
            assert b.min_information>0 and v.min_information>0.
            split=Gaussian(s,'B W U BU WU',custom=split_features(s)).fit()
            rows.append(dict(category=category,omit=omit,approach=len(s),capture=len(t),timing_changes=int(len(t)<len(z)),
                        interaction=r['coef'],se=r['se'],within=wald(split,['WU'])['coef'],between=wald(split,['BU'])['coef'],
                        time=wald(b,['U'])['coef'],time_se=wald(b,['U'])['se'],adjusted=wald(v,['U'])['coef'],
                        adjusted_se=wald(v,['U'])['se'],max_gradient=max(a.gradient,b.gradient,v.gradient,split.gradient)))
    dump(FISH/'omit.csv',rows)
    return rows
def scheduled(d):
    assert ((d.Trial_complete!=1)==(d.Predator_attacks_prey.fillna(-1)!=0)&d.Capture_Latency.isna()).all()
    groups=[];subjects=[];summary=[]
    for kind in ['all','toward']:
        obs=d.Capture_Latency.notna()
        direct=obs if kind=='all' else d.Heading_towards_prey==1.
        for c in [5,10,20,60,1.e8]:
            hit=(d.Capture_Latency<c)&direct
            phase=dict(scope=kind,cut=c if c<1.e7 else 'none')
            f=d.assign(rapid=hit,missing=d.Trial_complete!=1.,any_na=~obs).groupby(['Group','Treatment',ID]).agg(
              total=('Trial','size'),count=('rapid','sum'),unfinished=('missing','sum'),no_latency=('any_na','sum')).reset_index()
            f['rate']=f['count']/f['total']
            f['upper']=(f['count']+f['unfinished'])/f['total']
            f['unmeasured_upper']=(f['count']+f['no_latency'])/f['total']
            for row in f.to_dict(orient='records'):subjects.append(phase|row)
            measures=['rate','upper','unmeasured_upper']
            g=f.groupby(['Group','Treatment'])[measures].mean().unstack()
            u,p=g['rate']['U'],g['rate']['P']
            low=u-g['upper']['P'];high=g['upper']['U']-p
            lo_wide=u-g['unmeasured_upper']['P'];hi_wide=g['unmeasured_upper']['U']-p
            diff=u-p
            for name in g.index:
                groups.append(phase|dict(group=name,P=p[name],U=u[name],U_minus_P=diff[name],missing_min=low[name],missing_max=high[name]))
            sd=diff.std()/np.sqrt(len(diff))
            rows=f.groupby('Treatment')[['total','count','unfinished','no_latency']].sum()
            result=phase|{'P_'+k:v for k,v in rows.loc['P'].items()}|{'U_'+k:v for k,v in rows.loc['U'].items()}
            summary.append(result|dict(groups=len(g),mean_P=p.mean(),mean_U=u.mean(),U_minus_P=diff.mean(),group_se=sd,
               low=diff.mean()-t.isf(.025,len(diff)-1)*sd,high=diff.mean()+t.isf(.025,len(diff)-1)*sd,
               minimum=low.mean(),maximum=high.mean(),wider_min=lo_wide.mean(),wider_max=hi_wide.mean(),
               loo_low=min([diff.drop(j).mean() for j in diff.index]),loo_high=max([diff.drop(j).mean() for j in diff.index])))
    dump(FISH/'animals.csv',subjects);dump(FISH/'groups.csv',groups);dump(FISH/'scheduled.csv',summary)
    return summary
def run_ci():
    start=perf_counter()
    FISH.mkdir(exist_ok=True,parents=True)
    d,q,z=data()
    t=(d.Capture_time_s-d.Trigger_time_s-d.Capture_Latency).abs()
    assert t.count()==381 and t.max()<1.e-10
    m,w=original(d,q,z)
    print('models',len(m),'rounding',sum(r['matches_round'] for r in m),flush=True)
    earlier=estimate_speed(q);counts=scheduled(d);time=timing(d,q)
    print('timing',len(time),flush=True)
    l=leverage(q,z)
    print('leverage',len(l),flush=True)
    integ=run_ci2()
    book=dict(dataset=sha(DB),n=len(d),subjects=d[ID].nunique(),observed=int(t.count()),timestamp_error=t.max(),
       heading=len(q),rapid=len(z),heading_fish=q[ID].nunique(),rapid_fish=z[ID].nunique(),angle_sd=q.Prey_escape_angle_deg.std(),
       fits=len(m),rank_match=True,score_match=sum(r['matches_round'] for r in m),max_absolute_aicc=max(abs(r['difference']) for r in m),
       max_relative_aicc=max(abs(r['delta_error']) for r in m),max_derivative=max(r['audit_gradient'] for r in m),
       max_likelihood_gap=max(r['eval_error'] for r in m),max_auxiliary_gradient=max(r['max_gradient'] for r in l),
       boundary_score=max(r['score_group'] for r in integ),integration_rank=all(r['laplace_rank']==r['integrated_rank'] for r in integ),
       max_quadrature_error=max(r['seventeen_node_diff'] for r in integ),seconds=perf_counter()-start)
    put(FISH/'verification.json',book)
    print(book,flush=True)
if __name__=='__main__':run_ci()
