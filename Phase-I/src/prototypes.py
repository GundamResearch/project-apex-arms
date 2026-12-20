"""Fully re-solved matched controls for three changed heads. Long and fast, including failed attempts."""
from balance import *
from capture import capture
CP=RES/'concepts'
CONCEPTS={'C1':('F20_B08317','宽吻型','约束头颈平衡，偏重中段咬力。颈部支撑余量很小。'),
          'C2':('F20_B12113','短颅型','短颅缩短外力臂，损失前伸距离和闭颌速率。'),
          'C3':('F20_B18670','颈部余量型','保留较大的颈部余量，检验较保守的咬合增益。')}
def designs():
    ans={}
    for c,(tag,label,desc) in CONCEPTS.items():
        r=readj(BP/'ten_local'/tag/'meta.json')
        a=np.array(r['a']);opt={k:v for k,v in r['options'].items() if k not in ('solver','threshold')}
        assert evaluate(a,detail=True)['feasible']>=1.
        ans[c]=a,opt
    return ans
def main():
    CP.mkdir(exist_ok=True)
    entries=designs()
    t=time.perf_counter()
    meta={};jobs=[]
    for test,kw in dict(limit100={},**TESTS).items():
        for c,(a,opts) in entries.items():
            for m in MODES:
                tag=f'{c}_{test}_{m}'
                mode={'solver':m,'threshold':100. if test=='limit100' else 400.}
                jobs.append((a,tag,CP/'ode',10.,50 if test in ['limit100','nominal','fast_template','mu065','dt050','drive0995'] else 0,dict(**mode,**opts,**kw)))
                meta[tag]=dict(test=test,animal=c,frame=m)
    with Meter('concepts',.20) as mon:
        mon.stage='challenges'
        rs=group_jobs(jobs,CP/'active.csv',16)
        mon.stage='capture'
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(3) as ex:
            extra=list(ex.map(lambda c:capture(c+'_limit100_local',folder=CP/'ode'),entries.keys()))
    rows=[dict(**meta[r['tag']],**r) for r in rs];pairs=[]
    table(CP/'runs.csv',rows,keys=list(dict.fromkeys(k for d in rows for k in d)))
    for j in range(0,len(rows),2):
        p,l=rows[j:j+2];test=p['test'];c=p['animal']
        match=p['steps']==l['steps'] and abs(p['travel_m']-l['travel_m'])<1e-8
        if test in ('nominal','limit100'):
            assert match and l['pass'] and p['pass']
            ref0=readj(BP/'ten_local'/CONCEPTS[c][0]/'meta.json')['summary']
            assert ref0['peak_MPa']==l['peak_MPa']
        pairs.append(dict(test=test,animal=c,matched=match,completed=p['completed'] and l['completed'],stable=p['upright'] and l['upright'],
                 route_fail=max(p['route_samples'],l['route_samples']),pass_both=l['pass'] and p['pass'],
                 published=p['peak_MPa'],local=l['peak_MPa'],end_s=min(p['time_s'],l['time_s']),speed=l['mean_mps'],
                 contact_BW=l['peak_N_BW'],mech_Jkgm=l['mechanical_COT'],metabolic_Jkgm=l['metabolic_J']/l['mass_kg']/max(l['travel_m'],.01)))
    table(CP/'paired.csv',pairs)
    show={}
    for c,(a,opts) in entries.items():
        tag,label,desc=CONCEPTS[c]
        folder=CP/'ode'
        sources={k:{m:(folder/(c+'_'+k+'_'+m)).relative_to(ROOT).as_posix() for m in MODES} for k in ['nominal','fast_template','mu065','dt050','drive0995'] if any(r['animal']==c and r['test']==k and r['matched'] for r in pairs)}
        show[c]=dict(label=c,sub=label,cn=label,description=desc,pattern='femur',area=evaluate(a,detail=True)['area'],
                     a=a,load=c+'_limit100_local',records=sources)
    writej(RES/'showcase.json',show)
    stats=dict(n=len(rows),steps=int(sum(r['steps'] for r in rows)),n_capture=len(extra),capture_steps=sum(r['steps'] for r in extra),
               wall_s=time.perf_counter()-t,passed={c:sum(r['animal']==c and r['pass_both'] and r['test']!='limit100' for r in pairs) for c in entries})
    writej(CP/'summary.json',stats);print(stats);checkpoint('concepts',**stats)
if __name__=='__main__':main()
