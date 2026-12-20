"""Post-selection sensitivity. Small local perturbations and matched controls."""
from challenges import *
from robust_trials import solutions,TR
from ode import lens0
from monitor import Meter
OUT=RES/'mu_followup'
FRICTION=(.85,.80,.825,.835,.84,.845,.848,.849,.851,.852,.855,.86,.87,.875,.90,1.)
SINGLE=dict(dt050=dict(scale_dt=.5),dt075=dict(scale_dt=.75),dt080=dict(scale_dt=.80),dt125=dict(scale_dt=1.25),
      drive0995=dict(strength=.995),drive1005=dict(strength=1.005),drive0999=dict(strength=.999),drive1001=dict(strength=1.001),
      period0998=dict(clock_factor=.998),period1002=dict(clock_factor=1.002),
      inertia0=dict(tensor_fraction=0.),inertia1=dict(tensor_fraction=1.),
      eps09=dict(cone_eps='1e-9'),eps12=dict(cone_eps='1e-12'),
      soil099=dict(soil=.99),soil101=dict(soil=1.01))
CASES={**{'mu%04d'%round(mu*1000):{'traction':mu} for mu in FRICTION},**{k:dict(traction=.85,**v) for k,v in SINGLE.items()}}
def main():
    OUT.mkdir(exist_ok=True)
    pool=animals()
    pool.update(NR30=solutions()['NR30'])
    lens0('4')
    writej(OUT/'protocol.json',dict(cases=CASES,animals=list(pool),axes=list(MODES),sec=10.,target=100.,diagnostic=400.,exploratory=True))
    start=time.perf_counter()
    jobs=[]
    for test,delta in CASES.items():
        for name,(a,kw) in pool.items():
            for contact in ('box','disk'):
                for mode in MODES:
                    tag='_'.join([name,test,contact,mode])
                    params=dict(**kw,contact_model=contact,threshold=400.,solver=mode)
                    params.update(delta)
                    jobs.append((a.copy(),tag,OUT/'ode',10.,50 if test=='mu0850' else 0,params))
    with Meter('mu_followup',.5) as meter:
        meter.stage='spot_check'
        rows=group_jobs(jobs[:16],OUT/'reference.csv',8)
        old=next(z for z in readtab(TR/'comparisons.csv') if z['animal']=='NR30' and z['test']=='mu085')
        err=max(abs(float(old[z])-r['peak_MPa']) for z,r in zip(['published_box','local_box','published_disk','local_disk'],rows[12:16]))
        print('max prior peak difference',err,flush=True)
        assert err<1e-8
        meter.stage='perturbed'
        rows+=group_jobs(jobs[16:],OUT/'extras.csv',12)
    table(OUT/'runs.csv',rows,keys=list(dict.fromkeys(k for d in rows for k in d)))
    pairs=[]
    for ix in range(0,len(rows),4):
        p,l,d,e=rows[ix:ix+4]
        name,test,kind,m=p['tag'].split('_')
        assert e['tag']==name+'_'+test+'_disk_local'
        box=p['pass'] and l['pass']
        disk=d['pass'] and e['pass']
        speed=all(abs(r['mean_mps']/5.56-1)<=.03 for r in (p,l,d,e))
        for r,s in ((p,l),(d,e)):
            if r['completed'] and s['completed']:assert abs(r['travel_m']-s['travel_m'])<1e-7
        pairs.append(dict(animal=name,test=test,arm='mu' if test.startswith('mu') else 'extra',mu=CASES[test]['traction'],
             pass_box=box,pass_disk=disk,pass_both=box and disk,pass_speed=box and disk and speed,
             complete_box=p['completed'] and l['completed'],complete_disk=d['completed'] and e['completed'],
             box_t=min(p['time_s'],l['time_s']),disk_t=min(d['time_s'],e['time_s']),nonconv=d['cone_nonconv']+e['cone_nonconv'],
             p_box=p['peak_MPa'],l_box=l['peak_MPa'],p_disk=d['peak_MPa'],l_disk=e['peak_MPa'],
             box_max=max(p['peak_MPa'],l['peak_MPa']),disk_max=max(d['peak_MPa'],e['peak_MPa']),
             box_speed=l['mean_mps'],disk_speed=e['mean_mps'],box_cost=l['mechanical_COT'],disk_cost=e['mechanical_COT']))
    table(OUT/'paired.csv',pairs)
    summary=[]
    for name in pool:
        for arm in ('mu','extra'):
            v=[r for r in pairs if r['animal']==name and r['arm']==arm]
            summary.append(dict(animal=name,arm=arm,n=len(v),**{k:sum(r[k] for r in v) for k in ['pass_box','pass_disk','pass_both','pass_speed','complete_box','complete_disk','nonconv']},
                         passed='|'.join(r['test'] for r in v if r['pass_both'])))
    table(OUT/'summary.csv',summary)
    state=dict(n=len(rows),steps=int(sum(r['steps'] for r in rows)),paired=len(pairs),nonconv=sum(r['nonconv']>0 for r in pairs),
               passed=sum(r['pass_both'] for r in pairs),speed=sum(r['pass_speed'] for r in pairs),reference_err_MPa=err,seconds=time.perf_counter()-start)
    writej(OUT/'summary.json',state);checkpoint('mu_followup',**state);print(state)
if __name__=='__main__':main()