"""Matched environmental and controller stress tests at fixed 10 s.
An identical 400 MPa observation ceiling is used to avoid censoring one case sooner at 100 MPa.
All passes evaluated against 100 MPa after the full run. The S5 challenge is a distinct motion template.
"""
from allocation import *
CH=RES/'challenges'
TESTS={'nominal':{},'dt050':dict(scale_dt=.5),'dt080':dict(scale_dt=.8),'dt125':dict(scale_dt=1.25),
       'mu095':dict(traction=.95),'mu085':dict(traction=.85),'mu065':dict(traction=.65),
       'drive0995':dict(strength=.995),'drive1005':dict(strength=1.005),'drive097':dict(strength=.97),
       'period0998':dict(clock_factor=.998),'period1002':dict(clock_factor=1.002),
       'soil090':dict(soil=.9),'soil075':dict(soil=.75),'slope001':dict(grade=.01),'slope_001':dict(grade=-.01),
       'cross001':dict(crossgrade=.01),'fast_template':dict(code='5')}
def animals():
    plans=readj(FD/'plans.json')['designs']
    return {'Stan':(X0.copy(),{}),'F20':settings(plans['femur_120'],'moved',.5),'A20':settings(plans['wide_box_120'],'moved',.5)}
def main():
    CH.mkdir(exist_ok=True);t=time.perf_counter()
    jobs=[];meta={}
    writej(CH/'design.json',dict(tests=TESTS,animals={name:dict(a=a,options=o) for name,(a,o) in animals().items()}))
    for test,perturbation in TESTS.items():
        for name,(a,opts) in animals().items():
            for m in MODES:
                tag=name+'_'+test+'_'+m
                jobs.append((a.copy(),tag,CH/'ode',10.,50 if test in ['nominal','mu065','fast_template','dt050','drive0995'] else 0,
                       dict(solver=m,threshold=400.,**opts,**perturbation)))
                meta[tag]=dict(test=test,animal=name,frame=m)
    with Meter('challenges',.2) as mon:
        mon.stage='matched_ode'
        rs=group_jobs(jobs,CH/'active.csv',16)
    rows=[dict(**meta[r['tag']],**r) for r in rs]
    table(CH/'runs.csv',rows,keys=list(dict.fromkeys(k for d in rows for k in d)))
    pairs=[]
    for u in range(0,len(rows),2):
        p,l=rows[u:u+2];same=(p['steps']==l['steps'] and abs(p['travel_m']-l['travel_m'])<1.e-8)
        both=bool(p['pass'] and l['pass'])
        if p['completed'] and l['completed']:assert same
        pairs.append(dict(test=p['test'],animal=p['animal'],matched=same,completed=p['completed'] and l['completed'],
              stable=p['upright'] and l['upright'],route_fail=max(p['route_samples'],l['route_samples']),pass_both=both,
              published=p['peak_MPa'],local=l['peak_MPa'],end_s=min(p['time_s'],l['time_s']),
              speed=l['mean_mps'],contact_BW=l['peak_N_BW'],mech_Jkgm=l['mechanical_COT'],
              metabolic_Jkgm=l['metabolic_J']/l['mass_kg']/max(l['travel_m'],.01)))
    table(CH/'paired.csv',pairs)
    result={}
    for name in animals():
        keep=[v for v in pairs if v['animal']==name]
        result[name]=dict(complete=sum(v['completed'] for v in keep),passed=sum(v['pass_both'] for v in keep),
              valid=[v['test'] for v in keep if v['pass_both']],diagnostic=[v['test'] for v in keep if not v['matched']])
    stats=dict(animals=result,tests=len(TESTS),runs=len(rows),seconds=time.perf_counter()-t,steps=int(sum(r['steps'] for r in rows)))
    writej(CH/'summary.json',stats);checkpoint('challenges',**stats);print(stats)
if __name__=='__main__':main()
