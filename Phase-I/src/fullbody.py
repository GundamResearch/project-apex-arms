"""Balanced ODE transfer test. Selection is frozen in results/ode_selection.csv."""
from ode import *
from dynamics import ids
from collections import Counter
import json
from concurrent.futures import as_completed
P=RES/'fullbody'
def process(job):
    X,tag,folder,seconds,trace,options=job
    out=folder/tag
    m=out/'meta.json'
    if m.is_file():
        meta=readj(m)
        if np.array_equal(np.array(meta['a']),X) and meta['trace']==trace and meta['options']==json.loads(json.dumps(options,default=pyval)):
            v=meta['summary']
            if abs(v['target_s']-(seconds or 2.*v['period']))<1e-9:return v
    return run(X,tag,folder,seconds=seconds,trace=trace,**options)
def group_jobs(jobs,path,n=18):
    results={}
    with ThreadPoolExecutor(n) as pool:
        futs={pool.submit(process,item):item[1] for item in jobs}
        for f in as_completed(futs):
            tag=futs[f]
            try:r=f.result()
            except Exception as error:
                print('exception',tag,str(error)[:200],flush=True)
                raise
            results[tag]=r
            if len(results)%16==0 or len(results)==len(jobs):
                rows=[results[item[1]] for item in jobs if item[1] in results]
                table(path,rows,keys=list(dict.fromkeys(k for d in rows for k in d)))
                print(path.name,len(results),sum(int(r['pass']) for r in rows),'pass',flush=True)
    return [results[t[1]] for t in jobs]
def main():
    P.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    X,labels=ids()
    rec=readtab(RES/'ode_selection.csv')
    indices=[0]+[int(r['index']) for r in rec]
    assert len(set(indices))==193
    assert all(labels[int(r['index'])]==r['tag'] for r in rec)
    lens0('4')
    jobs=[(X[:,i],str(labels[i]),P/'short',0.,50,dict(solver='published')) for i in indices]
    with Meter('fullbody',.16) as mon:
        mon.stage='ODE_2cycles'
        rows=group_jobs(jobs,P/'short.csv')
        assert rows[0]['pass'] and abs(rows[0]['peak_MPa']-99.24787254433)<.0001
        # Long run for every survivor. Stan is retained even if no alternative survives.
        mon.stage='ODE_10s'
        live=[(it[0],it[1],P/'long',10.,50,it[-1]) for it,r in zip(jobs,rows) if r['pass']]
        rows2=group_jobs(live,P/'long.csv')
        mon.stage='diagnostic'
        # A high observation threshold reveals whether a design remains upright after first overload.
        # These do not count as successes at the S4 threshold.
        leaders=[v['best_id'] for v in readj(RES/'dynamics.json')['groups'][:2]]
        extra=[(X[:,i],str(labels[i]),P/'diagnostic',0.,50,dict(threshold=400.,solver='published',relax=True)) for i in indices if str(labels[i]) in leaders+['Stan']]
        rows3=group_jobs(extra,P/'diagnostic.csv')
        mon.stage='nearby_geometry'
        nearby=[(j[0],j[1],P/'relaxed',0.,50,dict(solver='published',relax=True)) for j,r in zip(jobs,rows) if r['reason']=='initial_geometry']
        rows4=group_jobs(nearby,P/'relaxed.csv') if nearby else []
    counts=dict(primary_reasons=dict(Counter(v['reason'] for v in rows[1:])),secondary_reasons=dict(Counter(v['reason'] for v in rows4)),n_relax=len(rows4),n_selected=192,short_pass=sum(r['pass'] for r in rows[1:]),long_pass=sum(r['pass'] for r in rows2[1:]),
        n_short_incl_ref=len(rows),n_long_incl_ref=len(rows2),n_diagnostic=len(rows3),all_steps=sum(int(r['steps']) for r in rows+rows2+rows3+rows4),
        short_arms={k:sum(r['pass'] for r in rows if r['tag'].startswith(k)) for k in ['F','O']},
        completed_no_upright=sum(r['completed'] and not r['upright'] for r in rows),
        median_stop_s=np.median([r['time_s'] for r in rows[1:]]),max_anchor_gap_m=max(r['anchor_error'] for r in rows),
        elapsed_s=time.perf_counter()-start)
    writej(P/'summary.json',counts);checkpoint('ODE192',**counts);print(counts)
if __name__=='__main__':main()