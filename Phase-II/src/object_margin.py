"""BW5. Continuous differential evolution, retaining best attempts, never furnishing upper bounds."""
from matched_score import *
from scipy.optimize import differential_evolution
from concurrent.futures import ThreadPoolExecutor
import os,psutil
BW5=allocation.BW/'boundary'
@lru_cache
def collision_relax(unrestricted):
    if not unrestricted:return matched_kernels(False)[0]
    h=header()
    h=h[:h.index('        int ok=')]+'''        int ok=1;
'''+h[h.index('        if(ok){\n            R T[6]'):]
    f=cpu(h).find_sites;f.restype=None
    return f
def get_scores(b,angle,mass=120.,mu=1.,relax=False,kg=BASEM):
    v=np.deg2rad(angle)
    n=len(angle)
    _,u,g=populate(b,v)
    book=surface_bank(u,False)
    target,window=object_data('wide',[mass])
    row=np.empty((14,2*n));code=np.empty(2*n,'i4')
    inputs=[u,hull('basis'),window,target,hand()[0],connected_edges(),*book,np.ones(n,'i4'),row,code]
    f=collision_relax(relax)
    f(*(ptr(x) for x in inputs),ct.c_int(n),ct.c_int(2*n))
    select=np.flatnonzero(code>0).astype('i4')
    score=np.zeros(2*n)
    if len(select):
        gr=np.ascontiguousarray((g/TO[None,:,None]).reshape(-1,9))
        weights=condition(b,mu=mu,kg=kg)
        log=np.empty(len(select),'f8')
        operate(False,1,len(select),np.ascontiguousarray(row[:,select]),select,target,gr,weights,log,n,len(select))
        score[select]=log
    ix=(score[:n]<score[n:])*n+np.arange(n)
    return score[ix],row[:,ix],code[ix]
def cases():
    for step in (0,20,50):
        for name,change in dict(screen={},liberal=dict(relax=True),static=dict(wmax=18.75,relax=True),plus_one=dict(shoulder=61.),
                minus_one=dict(shoulder=59.),extra_mu=dict(mu=1.02),less_mu=dict(mu=.98),heavy=dict(kg=20.),
                stress=dict(kg=50.),rest=dict(shoulder=60.,wmax=0.,wmin=0.),nominal_angles=dict(shoulder=40.,elbow=45.,wmin=-12.5)
                ).items():
            for rep in range(8):
                yield dict(name=name,step=step,seed=194204349+rep,relax=False,mu=1.,kg=BASEM,wmax=5.,wmin=-18.75,
                         shoulder=60.,elbow=67.5)|change
def evaluate(col):
    t=perf_counter()
    b=Shift(step=col['step'])
    passed=dict(mu=col['mu'],relax=col['relax'],kg=col['kg'])
    total=0;valid=0
    def score(a):
        nonlocal total,valid
        x=a.T.reshape(-1,3)
        z,_,_=get_scores(b,x,**passed)
        total+=len(x);valid+=int((z>0.).sum())
        return -z
    limit=[(-col['shoulder'],0.),(0.,col['elbow']),(col['wmin'],col['wmax'])]
    rng=np.random.default_rng(col['seed'])
    v=rng.random((96,3))
    if col['seed']%2:
        v[:36,0]=v[:36,0]**3
        v[:36,1]=v[:36,1]**3
        v[0,:2]=0.
        v[0,2]=np.clip(((-4.5 if col['step']>0 else 1.25)-col['wmin'])/max(1.e-9,col['wmax']-col['wmin']),0.,1.)
    limits=np.array(limit)
    v=limits[:,0]+np.diff(limits,axis=1).T*v
    ans=differential_evolution(score,limit,vectorized=True,updating='deferred',init=v,
               rng=rng,polish=False,maxiter=210,atol=1.e-11,tol=2.e-10)
    if not ans.fun<0.:
        return col|dict(score=0.,total=total,valid=valid,seconds=perf_counter()-t)
    x=ans.x;z,row,c=get_scores(b,x[None,:],**passed)
    q=row[:,0]
    report=dict(score=z[0],type=int(c[0]),shoulder_deg=x[0],elbow_deg=x[1],wrist_deg=x[2],vertex=int(q[8]),other=int(q[9]),
          part=q[10],sine=q[11],center_x=q[12],center_z=q[13],screen_applied=not col['relax'],total=total,valid=valid,
          iterations=ans.nit,converged=ans.success,seconds=perf_counter()-t)
    assert z[0]>0. and abs(z[0]+ans.fun)<1.e-10
    return col|report
def run():
    BW5.mkdir(parents=True,exist_ok=True)
    t=perf_counter()
    # Compile and load the shared caches before entering the thread pool.
    for v in (False,True):
        out=get_scores(Shift(step=20),np.array([[-60.,0.,-4.5]]),relax=v)
        assert abs(out[0][0]-.9971156657205648)<1.e-11
    jobs=int(os.environ.get('APEX_JOBS','14'))
    grid=list(cases());bundle=[]
    with Meter(.8) as meter,ThreadPoolExecutor(jobs) as service:
        for i,r in enumerate(service.map(evaluate,grid)):
            bundle.append(r)
            meter.active=r['name']
            if len(bundle)%8==0:
                df=pd.DataFrame(bundle);df.to_csv(BW5/'search.csv',index=False)
                print(i+1,len(grid),r['step'],r['name'],max(x['score'] for x in bundle[-8:]),round(perf_counter()-t,2),flush=True)
    put(BW5/'timing.json',dict(threads=jobs,runtime=perf_counter()-t,cpu_s=psutil.Process().cpu_times().user,
               attempts=len(df),poses=int(df.total.sum()),admitted=int(df.valid.sum()),meter=meter.stats()))
if __name__=='__main__':run()
