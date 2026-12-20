"""Retargeted inverse quantities. Physics inputs are replayed 10 kHz forces and 200 Hz poses.
Default screen uses the first two complete slow cycles. A later window is withheld.
"""
from morph import *
from scipy.spatial import ConvexHull
from scipy.signal import butter,sosfilt
from functools import lru_cache
from monitor import Meter
from reference import independent_section
REFS=readj(IN/'sections.json')
BONES=list(REFS)
VREF=bench['gait4']['mean_speed_in_full_cycles_m_s']
T0=bench['gait4']['cycle']
TRAIN_N=int(np.ceil(2*T0/1e-4))
def forces(code='4',window='train',hz=5.,reread=False):
    if hz==5. and not reread:
        st=np.load(RES/'gait'/f'{code}_loads5Hz.npz')
        load=[st[n] for n in BONES]
    else:
        data=np.load(RES/'gait'/f'{code}.npz')
        f=butter(2,hz,fs=10000,output='sos')
        load=[sosfilt(f,data[n][:,12:15],axis=0) for n in BONES]
    if window=='train':return [a[:TRAIN_N] for a in load]
    if window=='late':return [a[TRAIN_N:] for a in load]
    return load
def support_cloud(code='4',window='train',hz=5.,load=None):
    if load is None:load=forces(code,window,hz)
    dest=[];stats=[]
    for name,L in zip(BONES,load):
        sec=REFS[name]
        xy=np.array(sec['xy']);da=sec['pixel_area']
        points=xy[ConvexHull(xy).vertices]
        # Eq. (1) and (2), evaluated explicitly. An independent solver is in reference.py.
        I,J,K=sec['Ix'],sec['Iy'],sec['Ixy']
        den=I*J-K*K
        x,y=points.T
        B=np.stack([np.full(len(x),1./sec['area']),(J*y-K*x)/den,(K*y-I*x)/den],1)
        v=L[ConvexHull(L).vertices]
        # Compress the absolute linear support at a second level. Retain only original vertices.
        D=(v[:,None,:]*B[None,:,:]*1e-6).reshape(-1,3)
        hull=ConvexHull(np.r_[D,-D])
        core=D[np.unique(hull.vertices%len(D))]
        stats.append(dict(shaft=name,samples=len(L),active=len(xy),perimeter=len(x),force_hull=len(v),extreme=len(core),ref_MPa=abs(core.sum(1)).max()))
        dest.append(core)
    return dest,stats
@lru_cache(None)
def module():
    import cupy as cp
    return cp.RawModule(code=(ROOT/'src/transfer.cu').read_text('utf8'),options=('--std=c++17',))
def support(x,cloud,gpu=True):
    # x has shape (sample, section, 3), coefficients multiplying F/A, Mx and My.
    n=len(x);k=len(cloud)
    if gpu:
        import cupy as cp
        kernels=module().get_function('support')
        start=cp.asarray(np.cumsum([0]+[len(v) for v in cloud]).astype('i4'))
        P=cp.asarray(np.ascontiguousarray(np.concatenate(cloud,axis=0),dtype='f8'))
        z=cp.empty((n,k),dtype='f8')
        kernels((n,k),(256,),(P,start,cp.asarray(np.ascontiguousarray(x,dtype='f8')),z,np.int32(n),np.int32(k)))
        return z.get()
    return np.array([np.max(abs(x[:,j]@D.T),axis=1) for j,D in enumerate(cloud)]).T
def scales(q,s=None):
    a=np.array(q['area']).T; rx=np.array(q['ax']).T; ry=np.array(q['ay']).T
    r=np.array(q['armL']).T
    s=np.atleast_1d(s) if s is not None else np.atleast_1d(np.cbrt(q['mass']/M0))
    return np.tile(np.stack([s[:,None]/a,s[:,None]*r/(a*ry),s[:,None]*r/(a*rx)],-1),(1,2,1))
@lru_cache(None)
def frames(window='train'):
    z=np.load(RES/'gait/4.npz')
    a=np.stack([z[n] for n in BODY],0)
    if window=='train':a=a[:,a[0,:,0]<=2*T0,:]
    elif window=='late':a=a[:,a[0,:,0]>2*T0,:]
    Rw=Rotation.from_quat(a[:,:,7:11].reshape(-1,4),scalar_first=True).as_matrix().reshape(21,-1,3,3)
    wl=np.einsum('itkj,itk->itj',Rw,a[:,:,11:14])
    data=np.ascontiguousarray(np.concatenate([a[:,:,3:4],a[:,:,4:7],a[:,:,11:14],Rw.reshape(21,a.shape[1],9),wl],-1))
    return data,a[0,:,0],a[:,:,1:4].transpose(1,0,2)
def work_gpu(A,v=4.,window='train',batch=1536):
    import cupy as cp
    kernel=module().get_function('work')
    reduce=module().get_function('work_reduce')
    f,t,_=frames(window)
    u=cp.asarray(f);nt=len(t)
    values=[]
    checks={}
    for j in range(0,A.shape[1],batch):
        a=A[:,j:j+batch]
        gg=geom(a)
        r=collect(a,gg)
        leg=gg['hip_height']/ref['hip_origin'][2]
        times=leg*(VREF/v)
        d=r['new']-leg[:,None,None,None]*r['old'][None]
        parameters=np.concatenate([r['M'][:,:,None],to_mom(r['I']),d.reshape(len(leg),21,6)],axis=2)
        packed=cp.asarray(np.ascontiguousarray(parameters,dtype='f8'))
        scale=cp.asarray(np.stack([leg,1./times],axis=1))
        par=cp.asarray(np.array(r['parents'],np.int32))
        nc=len(leg)
        E=cp.empty((nc,21,nt),dtype='f8')
        sw=cp.empty((nc,2),dtype='f8')
        kernel(((nt+127)//128,nc),(128,),(u,packed,scale,par,E,np.int32(nc),np.int32(nt)))
        reduce((nc,),(256,),(E,sw,np.int32(nc),np.int32(nt)))
        score=sw.get()
        # Distances use prescribed speed times elapsed duration.
        values.append(score/(r['M'].sum(1)*v*(t[-1]-t[0])*times)[:,None])
        del packed,E,sw
    return np.concatenate(values)
def work_independent(a,v=4.,window='train',detail=False):
    r=scalar_rig(a)
    f,t,p=frames(window)
    f=f.transpose(1,0,2)
    Rw=f[:,:,7:16].reshape(len(t),21,3,3)
    leg=evaluate(a,detail=True)['leg'];clock=leg*VREF/v
    new,V,om=retarget(Rw,p,f[:,:,1:4],f[:,:,4:7],leg,clock,r)
    Iworld=Rw@r['I'][None]@Rw.transpose(0,1,3,2)
    E=r['M'][None]*(new[:,:,2]*9.81+.5*(V*V).sum(2))+.5*np.einsum('tij,tijk,tik->ti',om,Iworld,om)
    cost=np.array([np.maximum(0,np.diff(E.sum(1))).sum(),np.maximum(0,np.diff(E,axis=0)).sum()])/(r['M'].sum()*v*(t[-1]-t[0])*clock)
    if detail:return cost,E,new,V,om,t*clock
    return cost
def brute_peak(a,code='4',window='train'):
    q=evaluate(a,detail=True);s=a[0]
    rows=[]
    for j,(name,load) in enumerate(zip(BONES,forces(code,window))):
        i=j%3;sec=REFS[name]
        L=load*np.array([s**3,q['armL'][i]*s**4,q['armL'][i]*s**4])
        scale=s*np.array([q['ax'][i],q['ay'][i]])
        pts=np.array(sec['xy'])*scale
        B=np.c_[np.ones(len(pts)),pts[:,1],-pts[:,0]]
        # No support reduction in this check.
        beta=np.linalg.solve((B.T@B)*(sec['pixel_area']*np.prod(scale)),B.T)
        mx=max(np.abs(L[j:j+2048]@beta).max() for j in range(0,len(L),2048))
        rows.append(mx/1e6)
    return np.array(rows)
def run():
    pool=np.load(RES/'qualified/pool.npz')
    a=np.ascontiguousarray(np.column_stack([X0,pool['A']]),dtype='f8')
    q=evaluate(a,detail=True)
    start=time.perf_counter()
    with Meter('transfer') as mon:
        mon.stage='force-hull'
        cloud,stats=support_cloud()
        print('support',[(i['extreme'],round(i['ref_MPa'],3)) for i in stats],flush=True)
        mon.stage='project-6-shafts'
        cf=scales(q,a[0])
        t1=time.perf_counter()
        peak=support(cf,cloud)
        t2=time.perf_counter()
        mon.stage='energy'
        costs=work_gpu(a)
        t3=time.perf_counter()
        print('reference',peak[0],costs[0],flush=True)
        mon.stage='independent'
        idx=np.r_[0,np.random.default_rng(118832).choice(len(peak)-1,15,replace=False)+1]
        ind=np.stack([work_independent(a[:,i]) for i in idx])
        ep=abs(ind-costs[idx])
        test_i=idx[:5];bp=np.stack([brute_peak(a[:,i]) for i in test_i])
        es=abs(bp-peak[test_i])
        print('residual Mpa, J/kg/m',es.max(),ep.max(),flush=True)
        assert np.all(np.isfinite(peak)) and np.all(np.isfinite(costs))
        assert es.max()<2e-7 and ep.max()<1.e-9
        assert abs(peak[0].max()-99.24787254433)<1e-6
        assert (costs[:,1]>=costs[:,0]).all()
    np.savez_compressed(RES/'transfer.npz',peak=peak,cost=costs,coeff=cf,work_indices=idx,cpu_cost=ind,cpu_peak=bp)
    writej(RES/'transfer.json',dict(n=a.shape[1],samples_per_joint=TRAIN_N,frame_count=len(frames()[1]),shafts=stats,body_count=21,wall_s=time.perf_counter()-start,
        max_full_pixel_error_MPa=es.max(),brute_cases=len(test_i),max_energy_error_J_kg_m=ep.max(),energy_check_cases=len(idx),cost_s=t3-t2,support_s=t2-t1,
        ref_cost=costs[0],ref_peak=peak[0],bones=BONES))
    checkpoint('transfer',n=a.shape[1],time_s=time.perf_counter()-start)
if __name__=='__main__':run()