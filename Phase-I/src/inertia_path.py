"""Dependence on participating radial mass. Fixed alpha sweep independent of individual successes.
All runs observe to 10 s or a physical stop at an elevated stress termination ceiling;
the original 100 MPa criterion is imposed afterwards on the complete path.
"""
from ring_trials import *
def main():
    base=RD/'sweep';base.mkdir(exist_ok=True)
    jobs=[];t=time.perf_counter()
    for n in ['wide_box','hybrid']:
        for u in range(41):
            for m in MODES:
                f=u/40.
                tag=f'{n}_{m}_{u:02d}'
                kwargs=dict(solver=m,threshold=400.,**kwargs_ring(n,f))
                jobs.append((X0.copy(),tag,base,10.,50 if u%5==0 else 0,kwargs))
    with Meter('inertia_sweep',.25) as mon:
        mon.stage='iso-area'
        rows=group_jobs(jobs,RD/'sweep.csv',16)
    out=[]
    for i in range(0,len(rows),2):
        p,l=rows[i:i+2]
        assert p['steps']==l['steps'] and abs(p['travel_m']-l['travel_m'])<1.e-9
        out.append(dict(case=p['tag'].split('_published_')[0],frac=p['inertia_fraction'],steps=int(p['steps']),travel_m=p['travel_m'],
            published=p['peak_MPa'],local=l['peak_MPa'],worst=max(p['peak_MPa'],l['peak_MPa']),metabolic_J=p['metabolic_J'],
            complete=p['completed'],upright=p['upright'],pass_both=p['pass'] and l['pass'],speed=p['mean_mps'],
            delta_tensor=p['max_segment_tensor_rel'],delta_Izz=p['whole_yaw_delta']))
    table(RD/'paired_sweep.csv',out)
    info={}
    for name in ['wide_box','hybrid']:
        sub=[r for r in out if r['case']==name]
        info[name]=dict(n=len(sub),passed=sum(r['pass_both'] for r in sub),completed=sum(r['complete'] for r in sub),
                 peak_percentile=np.percentile([r['worst'] for r in sub],[0,25,50,75,100]),
                 passed_frac=[r['frac'] for r in sub if r['pass_both']])
    summary=dict(runs=len(rows),wall_s=time.perf_counter()-t,steps=int(sum(r['steps'] for r in rows)),info=info)
    writej(RD/'sweep_stats.json',summary);checkpoint('inertia-sweep',**summary);print(summary)
if __name__=='__main__':main()
