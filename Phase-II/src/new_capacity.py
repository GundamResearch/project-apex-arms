"""BS3. New actor tapes and a common set of directions under finite budgets."""
from new_assembly import *
import contact_socp as sc
from contact_panel import limits,METRIC
from concurrent.futures import ProcessPoolExecutor,as_completed
import os
DIRECTORY=HOLD/'loads'
TILE=512
STUDY=[k+'_'+t for k in ['axial','rise','dive','side','reverse'] for t in ['jaw','full']]+[
   'axial_raw','axial_free','axial_high','axial_low','axial_jaw_x4','axial_grip_x2','axial_one_side','rise_one_side']
def forces(z,i):
    G,c=sc.load_case(z,i)
    bounds=limits(G,z['joint'][i],z['cap'][i])
    u=sc.DIRECTION
    r=[]
    for k in ['axial','rise','dive','side','reverse']:
        r.append(sc.solve(G[:,:12],1.,c[:4],u[k]))
        r.append(sc.solve(G,1.,c,u[k],limits=bounds))
    r.append(sc.solve(G,1.,c,u['axial']))
    r.append(sc.solve(G[:3],1.,c,u['axial'][:3]))
    for mu in (2.,.5):r.append(sc.solve(G,mu,c,u['axial'],limits=bounds))
    t=c.copy();t[:4]*=4.
    r.append(sc.solve(G,1.,t,u['axial'],limits=bounds))
    tt=c.copy();tt[4:]*=2.
    r.append(sc.solve(G,1.,tt,u['axial'],limits=(bounds[0],2.*bounds[1])))
    P,a=sc.load_case(z,i,3,False)
    extra=limits(P,z['joint'][i],z['cap'][i])
    r.append(sc.solve(P,1.,a,u['axial'],limits=extra))
    r.append(sc.solve(P,1.,a,u['rise'],limits=extra))
    return r
def solve_batch(f,begin,z,sig):
    start=perf_counter()
    v=np.array([forces(z,i) for i in range(len(z['cap']))])
    assert np.isfinite(v).all() and v.shape[1:]==(len(STUDY),len(METRIC))
    rec=dict(start=begin,n=len(v),design=sig,seconds=perf_counter()-start,peak=v[:,:,2:5].max((0,1)).tolist())
    return checkpointer(f,rec,dict(capacity=v))
def baseplan(n):
    return dict(conditions=sha(HOLD/'feasible.npz'),solver=sc.clarabel.__version__,settings=STUDY,metrics=METRIC,n=n,tile=TILE)
def paths_load(n):
    for i in range(0,n,TILE):yield i,DIRECTORY/f'c{i:06d}.npz'
def run():
    DIRECTORY.mkdir(exist_ok=True,parents=True)
    d,z=current();n=len(d)
    keep=['cap','joint','coordinates','inward','guard','caps']
    a=baseplan(n);f=DIRECTORY/'plan.json'
    if f.exists():assert get(f)==a
    else:put(f,a)
    sig=sha(f);nj=int(os.environ.get('APEX_JOBS',6))
    t=perf_counter()
    with ProcessPoolExecutor(nj) as pool:
        jobs=[]
        for i,fn in paths_load(n):
            if fn.exists() and fn.with_suffix('.json').exists():
                m=get(fn.with_suffix('.json'));assert m['sha']==sha(fn) and m['design']==sig and m['start']==i
                continue
            jobs.append(pool.submit(solve_batch,fn,i,{k:z[k][i:i+TILE].copy() for k in keep},sig))
        for j,f in enumerate(as_completed(jobs)):
            q=f.result()
            if j%15==0 or j==len(jobs)-1:
                print(j+1,len(jobs),round(q['seconds'],2),round(perf_counter()-t,1),flush=True)
    put(DIRECTORY/'duration.json',dict(workers=nj,wall_s=perf_counter()-t,date=utc()))
if __name__=='__main__':run()
