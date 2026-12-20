"""Direct reruns with substituted, exactly iso-area masks and explicit inertia sensitivity."""
from rings import *
def kwargs_ring(n,f=0.):
    return dict(bitmap_file=n,tensor_fraction=f,bitmap_hash=sha(PAT/(n+'.json')))
def main():
    jobs=[];meta={};start=time.perf_counter()
    for n in readj(RD/'design.json')['names']:
        for m in MODES:
            for task,secs,frac,opts in [('two',0.,0.,{}),('ten',10.,0.,{}),('observe',10.,0.,dict(threshold=400.)),
                     ('fast',0.,0.,dict(code='5',threshold=100.)),('quarter',10.,.25,{}),('whole',10.,1.,{}),
                     ('half',10.,.5,{}),('inertia_observe',10.,.5,dict(threshold=400.))]:
                tag=n+'_'+m+'_'+task
                jobs.append((X0.copy(),tag,RD/'ode',secs,50 if secs else 0,dict(solver=m,**kwargs_ring(n,frac),**opts)))
                meta[tag]=dict(name=n,frame=m,test=task)
    with Meter('ring_ode',.15) as mon:
        mon.stage='forward'
        rs=group_jobs(jobs,RD/'run.csv',16)
    rows=[dict(**meta[r['tag']],**r) for r in rs]
    table(RD/'trials.csv',rows,keys=list(dict.fromkeys(k for d in rows for k in d)))
    ref=np.load(OUT/'ode/control_published_observe/trace.npz')
    direct=readtab(RD/'direct.csv')
    checks=[]
    for row in rows:
        if row['test']!='observe':continue
        ans=next(r for r in direct if r['name']==row['name'] and r['mode']==row['frame'] and r['code']=='4' and r['window']=='all')
        tag=row['tag'];x=np.load(RD/'ode'/tag/'trace.npz')
        checks.append(dict(tag=tag,reported=row['peak_MPa'],predicted=float(ans['peak']),error_MPa=abs(row['peak_MPa']-float(ans['peak'])),
                           state_error=abs(x['states']-ref['states']).max(),grf_error=abs(x['grf']-ref['grf']).max()))
    table(RD/'checks.csv',checks)
    assert all(r['error_MPa']<1.e-6 and r['state_error']<1.e-10 for r in checks)
    summary=dict(runs=len(rows),steps=int(sum(r['steps'] for r in rows)),wall_s=time.perf_counter()-start,
                 maximum_error_MPa=max(r['error_MPa'] for r in checks),max_section_area_error=max(r['section_area_error'] for r in rows),
                 passed=[r['tag'] for r in rows if r['pass'] and 'observe' not in r['tag']])
    writej(RD/'trial_stats.json',summary);print(summary);checkpoint('ring-trials',**summary)
if __name__=='__main__':main()
