"""BS4. Adversarial normal uncertainties, load directions and guarantees."""
from new_capacity import *
import error_cone as robust
from itertools import product
from scipy.spatial import ConvexHull
STRESS=HOLD/'tilt'
SITES={'axial':dict(five=5.,ten=10.,twenty=20.,tooth=[10.]*4+[0.]*2,hand=[0.]*4+[10.]*2),
        'rise':dict(ten=10.)}
MU={'slip':[1.]*4+[.5]*2,'hold':[1.]*4+[2.]*2,'dental':[.5]*4+[1.]*2,'dental_plus':[2.]*4+[1.]*2}
def axes(order=4):
    # Bound the sphere of pure translational forces, with moment zero about target centre.
    tri=np.array([v for v in product(range(-order,order+1),repeat=3) if sum(map(abs,v))==order])
    unit=sc.direction(tri)
    return np.r_[np.c_[unit,np.zeros_like(unit)],sc.DIRECTION['axial'][None],sc.DIRECTION['reverse'][None]]
def tags(key):
    if key=='directions':return list(map(str,range(len(axes()))))
    if key=='different':return list(MU)+['pitch','yaw','twist','ten_rotated','minus_ten','quarter','cut']
    return [a+'_'+t for a in SITES[key] for t in ('jaw','full')]
def solve(z,k,key,dirs):
    G,c=sc.load_case(z,k)
    b=limits(G,z['joint'][k],z['cap'][k])
    if key in SITES:
        a=[]
        for err in SITES[key].values():
            e=np.broadcast_to(err,6)
            a.extend([robust.solve(G[:,:12],c[:4],sc.DIRECTION[key],e[:4]),
                      robust.solve(G,c,sc.DIRECTION[key],e,b)])
        return a
    if key=='different':
        u=sc.DIRECTION['axial']
        a=[sc.solve(G,np.array(v),c,u,limits=b) for v in MU.values()]
        rot=lambda x:np.r_[np.cos(x)*u[0]-np.sin(x)*u[2],0.,np.sin(x)*u[0]+np.cos(x)*u[2],0.,0.,0.]
        for p in (sc.wrench(u[:3],[0.,0.,.35]),sc.wrench(u[:3],[0.,.20,0.]),sc.DIRECTION['twist'],
                  rot(np.pi/18),rot(-np.pi/18)):
            a.append(sc.solve(G,1.,c,p,limits=b))
        for q in (.25,.50):
            a.append(sc.solve(G,1.,c*np.r_[np.ones(4),q,q],u,limits=(b[0],q*b[1])))
        return a
    if key=='directions':
        return [sc.solve(G,1.,c,u,limits=b) for u in dirs]
    raise KeyError(key)
def worker(f,key,ids,z,sig):
    t=perf_counter()
    dirs=axes()
    values=np.array([solve(z,i,key,dirs) for i in range(len(ids))])
    assert np.isfinite(values).all() and values.shape==(len(ids),len(tags(key)),len(METRIC))
    return checkpointer(f,dict(design=sig,n=len(ids),tasks=len(ids)*len(tags(key)),section=key,
          peak=values[...,2:5].max((0,1)).tolist(),seconds=perf_counter()-t),dict(ids=ids,solutions=values))
def chunks(d):
    mask=(d.strict&(d['case']=='broad')&(d.tag=='liberal')&(d.family=='near'))
    assert d.index.equals(pd.RangeIndex(len(d)))
    part=pd.read_csv(DIRECTORY/'passers.csv.gz')
    success=part.query("case=='broad' & tag=='liberal' & family=='near'").index_of_solution.to_numpy()
    assert len(success)==1614 and mask.iloc[success].all()
    for name,idx,size in [('axial',success,96),('directions',success,48),('rise',np.flatnonzero(mask),384),('different',np.flatnonzero(mask),256)]:
        for i in range(0,len(idx),size):
            yield name,STRESS/f'{name}_{i:06d}.npz',idx[i:i+size]
def execute():
    STRESS.mkdir(exist_ok=True,parents=True)
    plan=dict(method=sha(DIRECTORY/'plan.json'),points=sha(HOLD/'feasible.npz'),
        markers={k:tags(k) for k in ('axial','rise','different','directions')},mu=MU,directions=axes().tolist(),
        coefficients=SITES,diagnostics=METRIC,minimum_nominal=1.,items=1614)
    fp=STRESS/'plan.json'
    if fp.exists():assert get(fp)==plan
    else:put(fp,plan)
    sig=sha(fp);nj=int(os.environ.get('APEX_JOBS',6))
    put(STRESS/'analytic.json',dict(check=robust.analytic_tests(),bracket=robust.sanity()))
    d,z=current();start=perf_counter()
    with ProcessPoolExecutor(nj) as pool:
        jobs=[]
        for key,f,ids in chunks(d):
            if f.is_file() and f.with_suffix('.json').exists():
                meta=get(f.with_suffix('.json'))
                assert meta['design']==sig and meta['sha']==sha(f)
                continue
            part={k:z[k][ids] for k in ['cap','joint','coordinates','inward','caps']}
            jobs.append(pool.submit(worker,f,key,ids,part,sig))
        for j,f in enumerate(as_completed(jobs)):
            b=f.result()
            if j%20==0 or j+1==len(jobs):
                print(j+1,len(jobs),b['section'],b['peak'],round(perf_counter()-start,2),flush=True)
    put(STRESS/'run.json',dict(wall=perf_counter()-start,workers=nj,at=utc()))
if __name__=='__main__':execute()
