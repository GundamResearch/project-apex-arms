"""BU. Focal family maps and passive traits alongside the original BM dynamics."""
from drop_edges import *
BU=BUDIR/'panel'
NS=192
def plan_bu():
    return dict(cells=[dict(cell=j,label=k) for j,k in enumerate(info_bu(None))],rep=NS,ticks=display_bu(DEPTH),
       history=TRAJECTORY,columns=ALL,regions=KEYS,derived=Endpoints.names,cuts=CUTS.tolist(),effects=TXNAMES,
       fate=FATES,bounds=EDGES,drops=DROPS,fixed=FIXED,markers=DROP_COL,genes=TRAITS,system=PATTERNS,seed=BSTART,
       law=sha(BUDIR/'predictions.json'),theory='Protocol 81b and family_theory.py',qa=sha(BUDIR/'qa.json'))
def run():
    BU.mkdir(exist_ok=True,parents=True)
    b=plan_bu();f=BU/'plan.json'
    if f.exists():assert get(f)==json.loads(json.dumps(b))
    else:put(f,b)
    sel=sha(f);t=perf_counter();s=None
    with Meter(.75) as log,ThreadPoolExecutor(1) as pool:
        job=None;hashes={}
        for t0 in b['cells']:
            j=t0['cell'];a=BU/f'p{j:04d}.npz'
            r=t0['label'];key=r['block'],PATTERNS[r['origin']][1]
            if a.exists() and a.with_suffix('.json').exists():
                m=get(a.with_suffix('.json'))
                assert sha(a)==m['sha'] and m['design']==sel and m['cells']==[j]
            else:
                log.active=a.stem
                if s is None:s=Descent()
                x,m=get_bu(s,r,NS,examples=(j in (0,1,3,4,86,128,235)))
                m.update(design=sel,cells=[j])
                if job:job.result()
                job=pool.submit(checkpointer,a,m,x)
                print(j+1,len(b['cells']),r['block'],r['origin'],r['geo'],r['rule'],m['adults'],
                    round(m['world_s'],2),round(m['autopsy']['drop_s'],2),round(m['autopsy']['tree_s'],2),
                    round(perf_counter()-t,1),flush=True)
                if log.records:dump(BU/('device_'+log.stamp.replace(':','-')+'.csv'),log.records)
            assert hashes.setdefault(key,m['origins'])==m['origins']
        if job:job.result()
    put(BU/('run_'+log.stamp.replace(':','-')+'.json'),dict(device=model(),observed=log.stats()))
if __name__=='__main__':run()
