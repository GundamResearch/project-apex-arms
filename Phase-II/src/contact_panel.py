"""BS2. Limits on each joint and grasp, with independent primal and dual diagnostics."""
from wrench_data import *
import contact_socp as sc
import friction
from concurrent.futures import ProcessPoolExecutor,as_completed
from scipy.spatial.transform import Rotation
import os
REPLAY=WSET/'capacity'
FULL=[.5,1.,2.]
METRIC=['primal','dual','residual','dual_error','gap','steps','solved','almost']
BLOCK=192
def labels():
    a=[]
    for k in ('teeth','assisted'):
        for test in ('below','at','above','one'):a.append(k+'_'+test)
    for mu in FULL:
        for scenario in ['teeth','assisted','torque','no_moment']:a.append(scenario+'_'+str(mu))
    return a+['rise','dive','side','reverse','fore','twist','sticky_hand','weak_hand','tooth_sticky','unpaired','discount']
def arms(table,state,lengths=None,amplifier=None):
    y=np.zeros((len(table),2,3,3));budget=np.zeros((len(table),3))
    gene=np.ones(len(table));h=np.array([q['contact'] for q in plan()['settings']])
    # q['contact'] scales the arm proxy after the anatomical budget was evaluated.
    s=table.linear.to_numpy()
    L=np.where(table.arm.to_numpy()>0,1.35,1.) if lengths is None else np.asarray(lengths)
    assert len(L)==len(table)
    p=state['posture']
    boost=h[p[:,0]//2] if amplifier is None else np.asarray(amplifier)
    scale=table.hand.to_numpy()/(1300.*s**2*table.score.to_numpy()*boost)
    for c,idx in table.groupby('case').indices.items():
        name=vol.CONFIG[c][0]
        theta=angular(name)[p[idx,4]]
        O,u,v,w,a,b,e,f=vol.geom(name)
        A,B,T=[Rotation.from_rotvec(k[:,None]*axis) for k,axis in zip(theta.T,[a,b,e])]
        normal=np.broadcast_to(a,(len(idx),3))
        D=A*B
        lengths=L[idx,None]
        ref=np.zeros((len(idx),3));ref[:,1]=O[1]
        J=ref+A.apply(u)*lengths
        K=J+D.apply(v)*lengths
        q=state['x'][idx]
        point=state['coords'][idx,2]*[1,-1,1]+np.c_[q[:,2],np.zeros(len(idx)),-q[:,3]]
        axis=np.stack([normal,A.apply(b),D.apply(e)],axis=1)
        delta=(point[:,None,:]-np.stack([ref,J,K],1))*s[idx,None,None]
        torque=np.cross(axis,delta)
        y[idx,1]=torque
        y[idx,0]=torque*[1,-1,1]
        budget[idx]=np.array([360.,189.,54.])*(scale[idx]*s[idx]**3*L[idx]/table.challenge.to_numpy()[idx])[:,None]
        # The original force was defined on the virtual pose. Check this relationship again.
        D0=K+(D*T).apply(w)*lengths
        r0=D0[:,None,:]-np.stack([ref,J,K],1)
        stress=abs(np.sum(np.cross(axis,r0)*f,axis=2))*650./np.array([360.,189.,54.])/lengths
        margin=1./np.maximum(1.,stress.max(1))
        assert np.max(table.score.to_numpy()[idx]-margin)<1.e-7
    assert (budget>0.).all() and np.min(scale)>0.
    return y,budget
def limits(G,trq,b):
    # Physical forces are in units of the animal-specific incident load.
    m=np.zeros((6,G.shape[1]))
    for j,k in enumerate([G.shape[1]-6,G.shape[1]-3]):
        m[3*j:3*j+3,k:k+3]=trq[j]@G[:3,k:k+3]
    ln=np.tile(b,2)
    return np.r_[m,-m],np.r_[ln,ln]
def measured(z,i):
    r=[]
    G,c=sc.load_case(z,i);M=G[:,:12];b=c[:4]
    for matrix,raw in [(M,z['threshold'][i,0]),(G,z['threshold'][i,1])]:
        for mu in (raw*.998,raw,raw*1.002,1.):r.append(sc.solve(matrix,mu))
    load=sc.DIRECTION['axial']
    bounds=limits(G,z['joint'][i],z['cap'][i])
    for mu in FULL:
        r.append(sc.solve(M,mu,b,load))
        r.append(sc.solve(G,mu,c,load))
        r.append(sc.solve(G,mu,c,load,limits=bounds))
        r.append(sc.solve(G[:3],mu,c,load[:3]))
    for key in ['rise','dive','side','reverse','fore','twist']:
        r.append(sc.solve(G,1.,c,sc.DIRECTION[key],limits=bounds))
    for factors in [[1.]*4+[2.]*2,[1.]*4+[.5]*2,[2.]*4+[1.]*2]:
        r.append(sc.solve(G,np.array(factors),c,load,limits=bounds))
    P,q=sc.load_case(z,i,3,False)
    r.append(sc.solve(P,1.,q,load,limits=limits(P,z['joint'][i],z['cap'][i])))
    k=c.copy();k[:4]*=.5
    r.append(sc.solve(G,1.,k,load,limits=bounds))
    return r
def batch(file,start,z,sig,folder):
    t=perf_counter()
    r=np.array([measured(z,j) for j in range(len(z['cap']))])
    assert r.shape[1:]==(len(labels()),len(METRIC)) and np.isfinite(r).all()
    return checkpointer(folder/file,dict(offset=start,count=len(r),seconds=perf_counter()-t,design=sig,peak=r[:,:,2:5].max((0,1)).tolist()),dict(result=r))
def prepare_data():
    d,z=database()
    trq,cap=arms(d,z)
    f=WSET/'thresholds.npz'
    with np.load(f) as g:th=g['critical']
    np.testing.assert_allclose(th[:,0],friction.mu_from_sine(friction.analytic(z['coordinates'],z['inward'])))
    out={k:z[k] for k in ['coordinates','inward','caps','guard']}
    out.update(joint=trq,cap=cap,threshold=th)
    return d,out
def main(folder=REPLAY):
    d,z=prepare_data()
    folder.mkdir(parents=True,exist_ok=True)
    run(folder,z,sha(WSET/'points.npz'),sha(WSET/'thresholds.npz'))
def run(folder,z,source,threshold):
    n=int(os.environ.get('APEX_JOBS',5));start=perf_counter()
    valid=len(z['cap'])
    path=folder/'plan.json'
    book=dict(source=source,threshold=threshold,n=valid,labels=labels(),metrics=METRIC,block=BLOCK,
       library='clarabel '+sc.clarabel.__version__,directions={k:v.tolist() for k,v in sc.DIRECTION.items()})
    if path.exists():assert get(path)==book
    else:put(path,book)
    sig=sha(path)
    with ProcessPoolExecutor(n) as pool:
        jobs=[]
        for j in range(0,valid,BLOCK):
            f=folder/f'l{j:06d}.npz'
            if f.exists() and f.with_suffix('.json').exists():
                a=get(f.with_suffix('.json'));assert a['sha']==sha(f) and a['design']==sig
                continue
            jobs.append(pool.submit(batch,f.name,j,{k:v[j:j+BLOCK].copy() for k,v in z.items()},sig,folder))
        for i,f in enumerate(as_completed(jobs)):
            info=f.result()
            if i%8==0 or i==len(jobs)-1:print(i+1,len(jobs),round(info['seconds'],2),round(perf_counter()-start,1),flush=True)
    put(folder/'duration.json',dict(workers=n,runtime=perf_counter()-start,time=utc()))
if __name__=='__main__':main()
