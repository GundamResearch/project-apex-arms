"""Post-selection census of all 980 hypothetical survivors, independent of the 192 frozen transfer slots.
Two cycles using the reference controller, local component convention, 400 MPa ceiling with a posteriori 100 MPa.
The additional radius experiment changes only inadmissible initial routes and is kept separate.
"""
from fullbody import *
from dynamics import *
from uncertainty import EXAMPLES
SAVE=RES/'survivors'
def main():
    SAVE.mkdir(exist_ok=True);X,labels=ids()
    d=np.load(RES/'holdout/metrics.npz');f=np.load(RES/'contact/compatibility.npz')
    assert np.array_equal(labels,d['names']) and np.array_equal(labels,f['ids'])
    strict=d['all_valid']&d['intersection'];strict[0]=False
    p=f['Y'];compat=(p[:,0]<=.010)&(p[:,5]<=.2)
    idx=np.flatnonzero(strict);indices=np.r_[0,idx]
    assert len(idx)>0
    writej(SAVE/'selection.json',dict(tested=labels[idx],compatible=labels[compat&strict],thresholds=[.01,.2],initial=int(strict.sum())))
    targets={}
    for i in indices:targets[str(labels[i])]=int(i)
    def job(tag,phase,relax=False,seconds=0.,mode='local'):
        opts=dict(solver=mode,relax=relax,threshold=400.)
        return X[:,targets[tag]],tag,SAVE/phase,seconds,50 if (seconds or tag in EXAMPLES) else 0,opts
    memo={};t=time.perf_counter()
    def submit(phase,jobs):
        if not jobs:memo[phase]=[];return []
        mon.stage=phase
        rows=group_jobs(jobs,SAVE/(phase+'.csv'),16)
        memo[phase]=rows
        return rows
    lens0('4')
    with Meter('survivors',.25) as mon:
        direct=submit('unadjusted',[job(tag,'unadjusted') for tag in targets])
        patched=submit('relaxed',[job(r['tag'],'relaxed',True) for r in direct if r['reason']=='initial_geometry'])
        # Replicate at 10 s in both coordinate conventions for all passing designs, plus the control.
        wins=[(v['tag'],mod) for rows,mod in [(direct,False),(patched,True)] for v in rows if v['pass'] and v['tag']!='Stan']
        for mode in ['local','published']:
            key=mode+'_ten'
            submit(key,[job(tag,key,mod,10.,mode) for tag,mod in [('Stan',False)]+wins])
    summary=[]
    ref={r['tag']:r for r in direct};adj={r['tag']:r for r in patched}
    match={}
    for key in ['local_ten','published_ten']:match[key]={r['tag']:r for r in memo[key]}
    for arm in ['F','O']:
        for subset in ['all','contact']:
            tags=[tag for tag,i in targets.items() if tag.startswith(arm) and (subset=='all' or compat[i])]
            base=[ref[tag] for tag in tags];alt=[adj[tag] for tag in tags if tag in adj]
            for n,arr in [('unadjusted',base),('relaxed_only',alt)]:
                survivors=[r['tag'] for r in arr if r['pass']]
                long=[tag for tag in survivors if all(match[k][tag]['pass'] for k in match)]
                summary.append(dict(arm=arm,subset=subset,route=n,n=len(arr),invalid=sum(r['reason']=='initial_geometry' for r in arr),
                                      complete=sum(r['completed'] for r in arr),upright=sum(r['completed'] and r['upright'] for r in arr),
                                      success_two=len(survivors),success_ten=len(long),winner='|'.join(long)))
    table(SAVE/'groups.csv',summary)
    stats=dict(runs={k:len(rows) for k,rows in memo.items()},steps={k:int(sum(r['steps'] for r in rows)) for k,rows in memo.items()},
           direct_two=[v[0] for v in wins if not v[1]],relaxed_two=[v[0] for v in wins if v[1]],
           both_ten=[tag for tag,mod in wins if all(match[k][tag]['pass'] for k in match)],elapsed_s=time.perf_counter()-t)
    writej(SAVE/'summary.json',stats);checkpoint('survivors',**stats);print(stats,flush=True)
if __name__=='__main__':main()
