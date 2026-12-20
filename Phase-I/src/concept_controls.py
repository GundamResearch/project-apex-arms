"""Apply the earlier frozen S4 controller experiment to C1-C3 with no reselection."""
from prototypes import designs,RES,readj,readtab,writej,table,group_jobs,Meter,np,time,checkpoint,sha
import paired_control as pc
OUT=RES/'concept_controls'
def main():
    OUT.mkdir(exist_ok=True)
    t=time.perf_counter()
    path=pc.CTR/'selection.json'
    selection=readj(path)
    X=np.array([[float(r['c'+str(i)]) for i in range(pc.DIM)] for r in readtab(pc.CTR/'control_vectors.csv')])
    selected=selection['union'];neutral=selection['neutral']
    assert len(selected)==29 and X.shape==(384,pc.DIM) and len(neutral)==8
    pool=designs()
    writej(OUT/'freeze.json',dict(control_sha=sha(pc.CTR/'control_vectors.csv'),selection_sha=sha(path),
          selected=selected,neutral=neutral,designs=pool,threshold_MPa=100,mean_speed=5.56,speed_tolerance=.03))
    def jobs(indices,phase):
        return [(a,tag,OUT/phase,sec,0,opts) for (a,tag,unused,sec,trace,opts) in pc.makejobs(pool,X,indices,phase)]
    from ode import lens0
    lens0('4')
    with Meter('concept_controls',.35) as mon:
        mon.stage='frozen384'
        short=group_jobs(jobs(np.arange(len(X)),'short'),OUT/'short.csv',16)
        tm=time.perf_counter()
        checkpoint('concept_controls_short',n=len(short),seconds=tm-t,steps=int(sum(r['steps'] for r in short)))
        mon.stage='frozen29'
        long=group_jobs(jobs(selected,'long'),OUT/'long.csv',16)
    pairs=[]
    for p,l in zip(long[::2],long[1::2]):
        n,ix,proj=p['tag'].split('_')
        assert proj=='published' and l['tag']==n+'_'+ix+'_local'
        ok=p['completed'] and l['completed'] and p['upright'] and l['upright'] and not p['route_samples'] and not l['route_samples']
        if ok:assert abs(p['travel_m']-l['travel_m'])<1e-8
        paired=p['pass'] and l['pass'] and abs(l['mean_mps']/5.56-1.)<=.03
        pairs.append(dict(animal=n,controller=int(ix),held=int(ix) in neutral,complete_upright=ok,pass_both=paired,published=p['peak_MPa'],local=l['peak_MPa'],
            peak=max(p['peak_MPa'],l['peak_MPa']),time_s=min(p['time_s'],l['time_s']),speed=l['mean_mps'],cost=l['mechanical_COT'],metabolic=l['metabolic_J']/l['mass_kg']/max(l['travel_m'],.01)))
    table(OUT/'pairs.csv',pairs)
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
    writej(OUT/'report.json',d);print(d,flush=True);checkpoint('concept_controls',**d)
if __name__=='__main__':main()