"""Equal-budget, identical controls for three morphologies; paired selection before long tests."""
from challenges import *
from control_patch import GROUPS,LIM,DIM
import moocore
from scipy.stats import qmc
CTR=RES/'controllers'
RSEED=[340021,340022,340023]
def prepare():
    CTR.mkdir(exist_ok=True)
    X=np.vstack([(qmc.Sobol(DIM,scramble=True,seed=seed).random_base2(7)*2-1)*scale*LIM for seed,scale in zip(RSEED,[.25,.50,1.])])
    assert len(np.unique(X,axis=0))==len(X)
    neutral=sorted(np.random.default_rng(7449501).choice(len(X),8,replace=False).tolist())
    writej(CTR/'protocol.json',dict(seeds=RSEED,neutral=neutral,neutral_seed=7449501,groups=GROUPS,bounds=LIM,per_shape=len(X)))
    table(CTR/'control_vectors.csv',[dict(number=k,**{f'c{u}':v for u,v in enumerate(row)}) for k,row in enumerate(X)])
    return X,neutral
def choose(runs,neutral):
    picks={};annot=[]
    for name in animals():
        rs=[r for r in runs if r['tag'].startswith(name+'_')]
        good=[r for r in rs if r['completed'] and r['upright'] and not r['route_samples'] and abs(r['mean_mps']/5.56-1.)<=.03]
        assert len(good)>=8,(name,len(good))
        ids=np.array([int(r['tag'].split('_')[1]) for r in good])
        obj=np.array([[r['peak_MPa'],r['mechanical_COT'],-r['mean_mps']] for r in good])
        front=moocore.is_nondominated(obj,keep_weakly=False)
        selected=[]
        def take(score,n):
            count=0
            for j in np.argsort(score,kind='stable'):
                key=int(ids[j])
                if key in selected or key in neutral:continue
                selected.append(key);count+=1
                if count==n:return
        take(obj[:,0],2)
        take(obj[:,1]+(~front)*100,1)
        take(obj[:,2]+(~front)*100,1)
        def dist(v):
            a=v.copy();a[:,2]*=-1
            return np.maximum.reduce([a[:,0]/100.-1.,a[:,1]/1.21-1.,5.56/a[:,2]-1.])
        take(dist(obj)+np.where(front,0.,100.),4)
        assert len(selected)==8
        picks[name]=selected
        for u,i in enumerate(ids):annot.append(dict(animal=name,ix=i,peak=obj[u,0],cost=obj[u,1],speed=-obj[u,2],front=front[u],chosen=i in selected))
    long=sorted(set(neutral+sum(picks.values(),[])))
    writej(CTR/'selection.json',dict(by_shape=picks,neutral=neutral,union=long))
    table(CTR/'eligible.csv',annot)
    return long
def makejobs(pool,X,indices,phase):
    jobs=[]
    for i in indices:
        for n,(a,opts) in pool.items():
            for m in MODES if phase=='long' else ['local']:
                tag=f'{n}_{i:03d}_{m}'
                jobs.append((a.copy(),tag,CTR/phase,10. if phase=='long' else 0.,50 if phase=='long' else 0,
                     dict(solver=m,drive=X[i].tolist(),threshold=400.,**opts)))
    return jobs
def main():
    t=time.perf_counter()
    X,neutral=prepare()
    pool=animals()
    from ode import lens0
    lens0('4')
    with Meter('controllers',.30) as mon:
        mon.stage='matched_384'
        short=group_jobs(makejobs(pool,X,np.arange(len(X)),'short'),CTR/'short.csv',16)
        selected=choose(short,neutral)
        tm=time.perf_counter()
        checkpoint('control-short',n=len(short),selected=selected,seconds=tm-t)
        print('union',len(selected),flush=True)
        mon.stage='crossed_10s'
        long=group_jobs(makejobs(pool,X,selected,'long'),CTR/'long.csv',16)
    pairs=[]
    for k in range(0,len(long),2):
        p,l=long[k:k+2];n,idx,_=p['tag'].split('_')
        ok=p['completed'] and l['completed'] and p['upright'] and l['upright'] and not p['route_samples'] and not l['route_samples']
        if ok:assert abs(p['travel_m']-l['travel_m'])<1e-8
        paired=p['pass'] and l['pass'] and abs(l['mean_mps']/5.56-1.)<=.03
        pairs.append(dict(animal=n,controller=int(idx),held=int(idx) in neutral,complete_upright=ok,pass_both=paired,published=p['peak_MPa'],local=l['peak_MPa'],
            peak=max(p['peak_MPa'],l['peak_MPa']),time_s=min(p['time_s'],l['time_s']),speed=l['mean_mps'],cost=l['mechanical_COT'],metabolic=l['metabolic_J']/l['mass_kg']/max(l['travel_m'],.01)))
    table(CTR/'pairs.csv',pairs)
    report={}
    for n in pool:
        sub=[r for r in short if r['tag'].startswith(n+'_')]
        use=[r for r in pairs if r['animal']==n]
        good=[r for r in use if r['pass_both']]
        report[n]=dict(short_runs=len(sub),short_completed=sum(r['completed'] for r in sub),short_local_pass=sum(r['pass'] for r in sub),
              long_pairs=len(use),completed_upright=sum(r['complete_upright'] for r in use),pass_both=len(good),neutral_pass=sum(r['held'] for r in good),
              lowest_peak=min(good,key=lambda a:a['peak']) if good else None)
    d=dict(total_short=len(short),total_long=len(long),seconds_short=tm-t,seconds_total=time.perf_counter()-t,
           steps=int(sum(r['steps'] for r in short+long)),by_shape=report)
    writej(CTR/'report.json',d);print(d,flush=True);checkpoint('controller',**d)
if __name__=='__main__':main()
