"""Held tests for a mass support informed by published hadrosaur reconstructions."""
from availability import *
SEED=44580161
MASS_SEED=2301973
D=R/'transfer'
def fossil_cases():
    for method in ('inter','DME'):
        for rep in ('ends','full','no_middle','no_low','no_high','grid','split','quarter','arithmetic'):
            base=fossil(method,'full' if rep in ('quarter','arithmetic') else rep,
                .25 if rep=='quarter' else 1.,'linear' if rep=='arithmetic' else 'log')
            yield (Setting(base,method+'_'+rep,origin='fossil'),512 if rep in ('ends','full','no_middle') else 256,16)
def perturb():
    # Prediction residuals from broad clade holdouts used as pseudo-errors.
    # Their transport to an extinct hadrosaur is not calibrated.
    a=pd.read_csv(OUT/'observations'/'quadrupeds.csv')
    a=a[a.use]
    e=np.log(a.M/a.out_clade).values
    r=np.random.default_rng(MASS_SEED)
    for mode in ['common','individual']:
        for j in range(32):
            factor=np.exp(r.choice(e,1 if mode=='common' else 11,replace=True))
            for rep in ('ends','full'):
                s=fossil('inter',rep,factor=factor)
                yield Setting(s,f'{mode}_{j:02d}_{rep}',origin='fossil'),32,16
def schedule_tests():
    for x in [.1,.3,.5,.7,.9]:
        for reset in (False,True):
            yield Setting(single(x),'core',reset=reset),512,16
    for x in [.2,.3,.4,.5,.6,.7,.8]:
        yield Setting(single(x),'dose05',active=.05),192,16
        yield Setting(single(x),'thin02',background=.02),192,16
    a=single()
    for y in (a.kg[0],a.kg[-1]):
        for reset in (False,True):
            s=Support((a.kg[0],y,a.kg[-1]))
            yield Setting(s,'duplicate',reset=reset),256,16
def all_cases():
    return [*fossil_cases(),*schedule_tests(),*perturb()]
def evaluate(p):
    df=score(D,p)
    f=df[df.origin.eq('fossil')].set_index('label')
    t=df[df.origin.eq('timing')].copy()
    t['theta']=t.theta.round(6)
    z=t[t.label=='core'].set_index(['reset','theta'])
    g=[]
    for method in ['inter','DME']:
        v=f.loc[method+'_full']
        for h in ['ends','no_middle','no_low','no_high','grid','split','quarter','arithmetic']:
            u=f.loc[method+'_'+h]
            g.append(dict(method=method,comparison=h,gap_change=u.gap-v.gap,simulation_se=np.hypot(u.gap_se,v.gap_se),early_change=(u.early_survival-v.early_survival),late_change=(u.late_survival-v.late_survival)))
    pd.DataFrame(g).to_csv(D/'fossil_contrasts.csv',index=False)
    u=[]
    for mode in ('common','individual'):
        for j in range(32):
            a,b=[f.loc[f'{mode}_{j:02d}_{rep}'] for rep in ('ends','full')]
            u.append(dict(mode=mode,j=j,lo=a.lo,hi=a.hi,gap_ends=a.gap,gap_repl=b.gap,reduction=a.gap-b.gap,early_ends=a.early_survival,early_full=b.early_survival,late_ends=a.late_survival,late_full=b.late_survival))
    u=pd.DataFrame(u)
    u.to_csv(D/'perturb.csv',index=False)
    timing=[]
    for reset in (False,True):
        v=z.loc[reset]
        effect=v.loc[.7,'timing']-v.loc[.3,'timing']
        se=np.hypot(v.loc[.7,'timing_se'],v.loc[.3,'timing_se'])
        timing.append(dict(reset=reset,at03=v.loc[.3,'timing'],at07=v.loc[.7,'timing'],contrast=effect,se=se,
            both_gain_at05=v.loc[.5,'total'],gain_se=v.loc[.5,'total_se']))
    pd.DataFrame(timing).to_csv(D/'timing.csv',index=False)
    primary=pd.DataFrame(g)
    met=dict(K1=bool(primary[primary.comparison=='ends'].gap_change.min()>.25),
        K2=bool(primary[primary.comparison=='no_middle'].gap_change.min()>.20),
        K3=bool(all(v['both_gain_at05']>.15 for v in timing)),
        K4=bool(all(v['contrast']>.08 for v in timing)))
    for m in ('common','individual'):
        a=u[u['mode']==m].reduction
        met[m]=dict(mean=a.mean(),median=a.median(),n=len(a),positive=int((a>0).sum()),zero=int((a==0).sum()),negative=int((a<0).sum()))
    put(D/'decisions.json',met)
    print(f.iloc[:18][['n','early','late','gap','gap_se']].round(4))
    print(z[['n','before','after','neither','both','timing','total']].round(4))
    print(met)
if __name__=='__main__':
    p=all_cases()
    if 'score' not in sys.argv:launch(D,p,SEED,13)
    evaluate(p)