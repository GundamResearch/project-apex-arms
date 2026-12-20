"""Pair-level analysis of local versus foreign establishment. No p-values on duplicated hosts."""
from home_panel import *
from scipy.stats import t
from resident_score import shapley,linear
from window_scores import paired
from world_score import writegzip
KEYS_HOME=['alive','area','expected','early','abundance','collection','adult_mass','injury','adequacy']
MEASURES=['fresh','shared','need','kill','fitness','work','ratio','kg_body','seen','matched','intercept','injury','dental','learn','retain','prefer']
def read_home(group):
    folder=HOME/group;f=folder/'plan.json';h=sha(f);b=get(f)
    assert b==plan(group)
    n=2*b['rep'];width=2*b['width']
    stage_trace={};stage={};metadata=[];earlier=[];tape={};summary=[];records=[];phases=[];genes=[];blocks={}
    for name in (b['conditions'] if group=='additional' else ['shared']):
        keep=[];donor=[];profiles=[]
        for off in range(0,n,width):
            a=folder/f'prior_{name}_{off:04d}.npz';report=get(a.with_suffix('.json'))
            assert sha(a)==report['sha'] and report['design']==h
            earlier.append(report)
            with np.load(a) as z:
                keep.append(z['eligible']);donor.append(z['stock']);profiles.append(z['initial'][:,:,0].sum(1))
        v=np.concatenate(keep);pool=np.concatenate(donor)
        assert np.array_equal(v[::2],v[1::2])
        stage[name]=(v,pool)
        previous=np.concatenate(profiles)
        records.append(dict(name=name,worlds=n,prior_death=sum(previous==0),insufficient=sum(previous<pool.shape[1]),
                  eligible_pairs=sum(v[::2]),source_k=pool.shape[1],mean_source_n=previous.mean()))
    pd.DataFrame(records).to_csv(folder/'eligibility.csv',index=False)
    for j,row in enumerate(b['cells']):
        label=row['assay'];origin=row['origin'];arm=row['policy'];k=row['mask'];key=(label,arm,k)
        v,pool=stage[label if group=='additional' else 'shared']
        res=[]
        for off in range(0,n,width):
            fn=home_file(folder,j,off)
            q=get(fn.with_suffix('.json'))
            assert sha(fn)==q['sha'] and q['design']==h and q['row']==row and q['offset']==off and q['cell']==j
            assert tape.setdefault((label,off),q['key'])==q['key']
            with np.load(fn) as z:res.append({i:z[i] for i in z.files})
            metadata.append(q)
        x={u:np.concatenate([z[u] for z in res]) for u in res[0]}
        census=x['counts'];F=census[:,:,0].astype('f8');alive=(F[:,-1]>0.).astype('f8')
        assert np.array_equal((F[:,0]>0),v) and not np.any(F[~v])
        assert np.array_equal(census[:,-1],x['regional'].sum(1))
        if k<0:np.testing.assert_allclose(x['sample'],pool.mean(1),atol=0.,rtol=0.)
        if k==15:np.testing.assert_allclose(x['sample'],pool[np.arange(n)^1].mean(1),atol=0.,rtol=0.)
        if k>=0:
            for bit,cols in enumerate(BLOCKS.values()):
                a=x['sample'][:,cols]
                np.testing.assert_array_equal(a,blocks.setdefault((label,bit,(k>>bit)&1),a))
        if label=='identical' and k>=0:
            np.testing.assert_array_equal(F,stage_trace[label,arm])
        if label=='identical' and k<0:
            stage_trace[label,arm]=F.copy()
        y=x['opening'];initial=F[:,0].clip(min=1)
        def entry(g):return y[:,RECENT.index('focal.'+g)]/initial
        allmetrics=dict(alive=alive,area=F[:,:-1].sum(1),expected=x['expected'][:,0],
              early=(F[:,32]>0.).astype(float),abundance=F[:,-1],collection=entry('fresh')+entry('shared'),
              adult_mass=entry('kg_body'),injury=entry('injury'),adequacy=entry('ratio'))
        blocks0={col:entry(col) for col in MEASURES if 'focal.'+col in RECENT}
        stage_key=label if group=='additional' else 'shared'
        pairmask=v[::2]
        assert pairmask.sum()>1
        stage[key]=dict(host=allmetrics,valid=pairmask,activity=blocks0)
        s=row|dict(cell=j,attempted_pairs=n//2,eligible_pairs=sum(pairmask),eligible_placements=sum(v),retained=int(alive.sum()))
        for a,t0 in allmetrics.items():s[a]=t0[v].mean();s['all_'+a]=t0.mean()
        s.update({'first_'+a0:z0[v].mean() for a0,z0 in blocks0.items()})
        summary.append(s)
        mean=x['sample'][v].mean(0)
        for l,k1 in enumerate(AG):
            genes.append(row|dict(cell=j,coordinate=k1,mean=mean[l],between_sd=x['sample'][v,l].std(ddof=1)))
        for t0 in range(265):
            phases.append(row|dict(cell=j,update=t0,worlds=len(F),eligible=sum(v),alive=sum(F[:,t0]>0),
                  N=F[:,t0].sum(),average=F[v,t0].mean()))
    d=pd.DataFrame(summary)
    d.to_csv(folder/'summary.csv',index=False)
    writegzip(pd.DataFrame(genes),folder/'bodies.csv.gz');writegzip(pd.DataFrame(phases),folder/'trajectory.csv.gz')
    stats=dict(worlds=sum(a['n'] for a in metadata),updates=sum(a['n']*a['age'] for a in metadata),
               pre_worlds=sum(a['n'] for a in earlier),pre_updates=sum(a['n']*a['prepared'] for a in earlier),
               terminal_seconds=sum(a['seconds'] for a in metadata),startup_seconds=sum(a['duration'] for a in earlier),
               breeders=np.sum([a['breeders'] for a in metadata],0).tolist(),pre_breeders=np.sum([a['breeders'] for a in earlier],0).tolist(),
               trials=int(sum(24*sum(a['breeders'][:2]) for a in metadata+earlier)),
               peak_error=np.max([a['max_err'] for a in metadata+earlier],0).tolist())
    put(folder/'scope.json',stats)
    print(group,stats)
    return stage,b,d
def reduce_hosts(a):return a.reshape(-1,2).mean(1)
def report_home(group):
    x,b,d=read_home(group)
    folder=HOME/group;rows=[];win=[];sh=[]
    if group=='swaps':
        ok=x['paired','whole',0]['valid']
        for measure in KEYS_HOME:
            y={k:reduce_hosts(x['paired','whole',k]['host'][measure])[ok] for k in range(16)}
            for name,v in zip(BLOCKS,shapley(y,[1,2,4,8])):
                sh.append(dict(outcome=measure,feature=name,base=y[0].mean(),full=y[15].mean())|linear(v,12 if measure in KEYS_HOME[:3] else 24))
        t0=pd.DataFrame(sh);t0.to_csv(folder/'shapley.csv',index=False)
        print(t0[t0.outcome.isin(KEYS_HOME[:3])].round(5).to_string(index=False))
        return
    q1=12
    for a,pol in product(b['conditions'],b['arms']):
        for i,j,name in ((-1,15,'home'),(15,0,'foreign_vs_naive'),(-1,0,'home_vs_naive')):
            pair=x[a,pol,i];ref=x[a,pol,j];valid=pair['valid'];assert np.array_equal(ref['valid'],valid)
            for k in KEYS_HOME:
                u=pair['host'][k];v=ref['host'][k]
                for ok,support in ((valid,'eligible'),(np.ones_like(valid),'attempted')):
                    cv=(u-v).reshape(-1,2)[ok]
                    selected=(group=='core' and a=='paired' and pol in ('whole','never') and i!=j and name!='home_vs_naive' and support=='eligible' and k in KEYS_HOME[:3])
                    score=linear(cv.mean(1),q1 if selected else 1)
                    result=dict(setting=a,policy=pol,label=name,measure=k,basis=support,primary=selected,
                        a=reduce_hosts(u)[ok].mean(),b=reduce_hosts(v)[ok].mean(),
                        within=np.corrcoef(cv.T)[0,1] if cv.std(0).min()>0 else np.nan)
                    if k=='alive':
                        w=cv.mean(1)
                        result.update(advantage=sum(w>0),cost=sum(w<0),tie=sum(w==0),
                           plus_host=sum((cv>0).ravel()),minus_host=sum((cv<0).ravel()),plus_two=sum(w==1.),minus_two=sum(w==-1.),
                           in_band=score['low']>-.025 and score['high']<.025)
                    rows.append(result|score)
    t0=pd.DataFrame(rows)
    if group=='core':assert t0.primary.sum()==12
    t0.to_csv(folder/'effects.csv',index=False)
    if group=='core':
        print(t0[t0.primary][['policy','label','measure','n','a','b','estimate','low','high']].round(6).to_string(index=False))
    else:
        print(t0.query("basis=='eligible' and policy=='whole' and measure=='alive' and label=='home'")[['setting','n','a','b','estimate','low','high']].round(4).to_string(index=False))
if __name__=='__main__':
    for g in ('core','swaps','additional'):report_home(g)
