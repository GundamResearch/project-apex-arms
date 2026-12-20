"""Supplementary size response. Same 21-body solver and resources at each length scale.
A propagation test with dynamically similar initial conditions, not a speed optimization.
"""
from prototypes import *
from challenges import animals
from ode import lens0
ASIZE=RES/'size_trials'
SCALES=[.84,.88,.92,.95,.97,.98,.99,.995,1.,1.005,1.01,1.02,1.03,1.05,1.08,1.12,1.19]
POLICIES=['common','pulse','ground','both']
def main():
    ASIZE.mkdir(exist_ok=True)
    pool={**animals(),**designs()}
    jobs=[];entries=[]
    for s in sorted(SCALES,key=lambda u:abs(u-1.)):
        for pol in (POLICIES if s!=1 else [POLICIES[0]]):
            for n,(a,opts) in pool.items():
                v=a.copy();v[0]=s
                q=evaluate(v,detail=True);gg=q['shape']
                assert abs(U@gg['muscle_ratio']-U.sum())<1.e-8 and abs(K@gg['bone_ratio']-K.sum())<1.e-8
                for m in MODES:
                    tag='%s_%04d_%s_%s'%(n,round(1000*s),pol,m)
                    jobs.append((v,tag,ASIZE/'ode',10.,0,dict(**opts,threshold=400.,solver=m,
                            amplitude=s if pol in ('pulse','both') else 1.,common_ground=pol in ('common','pulse'))))
                entries.append(dict(animal=n,s=s,policy=pol,muscle_kg=s**3*U.sum(),mineral_kg=s**3*K.sum(),
                        feasible=q['feasible'],head_pass=bool(min(q['checks'][0],q['checks'][3],q['checks'][4])>=1),
                        bite_N=q['bite'],reach_m=q['reach'],mass_kg=q['mass'],yaw_before_kgm2=q['yaw']))
    t=time.perf_counter()
    table(ASIZE/'design.csv',entries)
    lens0('4')
    with Meter('size_trials',.45) as mon:
        mon.stage='scale'
        results=group_jobs(jobs,ASIZE/'runs.csv',16)
    pairs=[];same_count=0
    base=[r for r in readtab(CH/'paired.csv')+readtab(CP/'paired.csv') if r['test']=='nominal']
    for (p,l,e) in zip(results[::2],results[1::2],entries):
        assert p['tag'].replace('published','local')==l['tag']
        assert abs(p['mass_kg']-e['mass_kg'])<1.e-6
        match=p['steps']==l['steps'] and abs(p['travel_m']-l['travel_m'])<1e-7
        ok=p['pass'] and l['pass']
        if p['completed'] and l['completed']:assert match
        if e['s']==1:
            b=next(r for r in base if r['animal']==e['animal'])
            for v,u in [(p,'published'),(l,'local')]:assert abs(v['peak_MPa']-float(b[u]))<1e-8
            same_count+=1
        pairs.append(dict(**e,end_s=min(p['time_s'],l['time_s']),matched=match,saturated=int(l.get('saturated_pulses',0)),
                 complete=p['completed'] and l['completed'],stable=p['upright'] and l['upright'],
                 route_samples=max(p['route_samples'],l['route_samples']),pass_both=ok,pass_speed=ok and abs(l['mean_mps']/5.56-1)<=.03,
                 peak_p_MPa=p['peak_MPa'],peak_l_MPa=l['peak_MPa'],peak_MPa=max(p['peak_MPa'],l['peak_MPa']),
                 speed=l['mean_mps'],speed_relative=l['mean_mps']/np.sqrt(e['s']),mech_COT=l['mechanical_COT'],
                 metabolic_COT=l['metabolic_J']/l['mass_kg']/max(l['travel_m'],.01)))
    table(ASIZE/'pairs.csv',pairs)
    checks=[]
    for n in pool:
        for pol in POLICIES:
            chosen=[r for r in pairs if r['animal']==n and (r['policy']==pol or r['s']==1)]
            assert len(chosen)==17
            checks.append(dict(animal=n,policy=pol,n=len(chosen),complete=sum(r['complete'] for r in chosen),
                      passed=sum(r['pass_both'] for r in chosen),same_speed=sum(r['pass_speed'] for r in chosen),
                      pass_s='|'.join(str(r['s']) for r in sorted(chosen,key=lambda j:j['s']) if r['pass_both'])))
    table(ASIZE/'per_shape.csv',checks)
    report=dict(cases=len(pairs),solves=len(results),steps=int(sum(r['steps'] for r in results)),base_matches=same_count,
           passed=sum(r['pass_both'] for r in pairs),same_speed=sum(r['pass_speed'] for r in pairs),seconds=time.perf_counter()-t)
    writej(ASIZE/'summary.json',report);print(report,flush=True);checkpoint('size_trials',**report)
if __name__=='__main__':main()