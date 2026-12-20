"""Independent rigid-body linear and angular momentum balance and pointwise foot slip."""
from common import *
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial.transform import Rotation
from argparse import ArgumentParser
import xml.etree.ElementTree as ET
from monitor import Meter
import multirate as timing, feedback as fb
import gzip,tempfile,subprocess,math
OUT=RES/'ground'
PW=RES/'power'
NAMES='fx fy fz mx my mz gravity_x gravity_y friction_pre friction_post friction_pos friction_neg normal_work negative_fz positive_fz outside_disk slip_pre slip_post high_pre high_post left_fz right_fz nonfoot_fz n_points'.split()
def plan():
    cfg=readj(PW/'protocol.json')
    exe={g:sha(ROOT/f'third_party/ground_{g}.exe') for g in ('box','disk')}
    r=dict(schedule=cfg['schedule'],base=sha(PW/'protocol.json'),execs=exe,probe=sha(ROOT/'src/ground_probe.h'),
          note=sha(ROOT/'docs/地面冲量与滑移.md'),fields=NAMES,mu=.85,dt=.0001,mode='local')
    p=OUT/'protocol.json'
    if p.exists():assert r==readj(p)
    else:writej(p,r);checkpoint('ground_lock',n=len(r['schedule']),sha=sha(p))
    return r
def dynamics(xml,names,z):
    bodies={el.get('ID'):el for el in ET.fromstring(xml).findall('BODY')}
    x=[bodies[tag] for tag in names]
    init=np.array([np.concatenate([nvec(a.get(t).replace('World ','')) for t in ('Position','Quaternion','LinearVelocity','AngularVelocity')]) for a in x])
    items=np.concatenate((init[None],z),axis=0)
    m=np.array([float(a.get('Mass')) for a in x]);M=m.sum()
    def tensor(a):
        xx,yy,zz,xy,xz,yz=nvec(a.get('MOI'))
        return [[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]]
    I=np.array([tensor(a) for a in x])
    V=items[:,:,7:10];r=items[:,:,:3];w=items[:,:,10:13]
    R=Rotation.from_quat(items[:,:,3:7].reshape(-1,4),scalar_first=True).as_matrix().reshape(len(items),len(x),3,3)
    rot=R@I@np.swapaxes(R,-1,-2)
    H=np.sum((rot@w[...,None])[...,0]+np.cross(r,V*m[:,None]),1)
    P=(m[:,None]*V).sum(1)
    com=(m[:,None]*r).sum(1)/M
    return P,H,com,M
def trial(params):
    k,c,gnd=params
    ident='_'.join(params);out=OUT/'runs'/ident
    out.mkdir(parents=True,exist_ok=True)
    config,previous=timing.sources(k,c,gnd,'local')
    exe=ROOT/'third_party'/f'ground_{gnd}.exe'
    target=readj(PW/'runs'/ident/'report.json')
    base=readj(RES/'multirate/runs'/(ident+'_local_100')/'meta.json')
    xml=gzip.decompress((config/'configuration.xml.gz').read_bytes())
    controls=np.r_[fb.BASE_T,4.,.04,.05,.024,.10,fb.WT,fb.BINS.ravel()].astype('<f8').tobytes() if c=='G19' else b''
    ref=previous/'trace.npz'
    sig=hashlib.sha256(xml+controls+sha(exe).encode()+sha(ref).encode()+sha(__file__).encode()).hexdigest()
    rep=out/'audit.json';data=out/'impulses.npz'
    if rep.exists() and data.exists() and readj(rep)['sig']==sig and sha(data)==readj(rep)['history']:return readj(rep)
    start=time.perf_counter()
    dt=1.e-4
    with tempfile.TemporaryDirectory(dir=W,prefix='apx_force_') as h:
        w=Path(h);(w/'src.xml').write_bytes(xml);(w/'trace.flag').write_text('50')
        if controls:(w/'feedback.f64').write_bytes(controls)
        p=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=w,capture_output=True,timeout=480,
                env=dict(os.environ,APEX_CONE_EPS='1e-11'))
        (out/'solver.log').write_bytes(p.stdout+p.stderr);p.check_returncode()
        summary={a:float(b) for a,b in readtab(w/'summary.csv')[0].items()}
        for v in ('time_s','steps','travel_m','mechanical_J','metabolic_J','impulse_x','impulse_y','impulse_z'):
            assert summary[v]==target['summary'][v],(v,summary[v],target['summary'][v])
        points=w/'ground.f64'
        raw=np.fromfile(points,'<f8').reshape(-1,24)
        raw_digest=sha(points)
        assert len(raw)==target['steps'] and np.isfinite(raw).all()
        trace=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
        with np.load(ref) as z:
            assert np.array_equal(trace[:,1:274].reshape(-1,21,13),z['states'])
            assert np.array_equal(trace[:,280:290],z['grf']) and np.array_equal(trace[:,-2:],z['energy'])
            assert np.allclose(raw[::50,:3],z['grf'][:,:3]+z['grf'][:,5:8],atol=1.e-7,rtol=1.e-11)
            P,H,COM,M=dynamics(xml,z['bodies'],z['states'])
        if gnd=='disk':assert int(readtab(w/'disk.csv')[0]['nonconv'])==0
    time0=trace[:,0];end=np.arange(1,len(raw)+1,50)
    assert len(end)==len(time0) and np.max(abs(time0-end*dt))<1.e-8
    # Each frame stores all increments since the preceding sample. Include a separate remainder if needed.
    begins=np.r_[0,end[end<len(raw)]]
    widths=np.diff(np.r_[begins,len(raw)])
    I=np.add.reduceat(raw,begins,axis=0)*dt
    I[:,23]=np.rint(I[:,23]/dt)
    impulses=I[:len(end),:3].copy()
    grav=np.zeros_like(impulses)
    grav[:,2]=-M*9.81*widths[:len(end)]*dt
    impulses+=grav
    tau=I[:len(end),3:6].copy()
    tau[:,:2]+=I[:len(end),6:8]
    dsP=np.diff(P,axis=0);dsH=np.diff(H,axis=0)
    line=np.cumsum(impulses,0)-(P[1:]-P[0])
    rot=np.cumsum(tau,0)-(H[1:]-H[0])
    coarse=raw[::50,:3]*widths[:len(end),None]*dt+grav
    bad=np.cumsum(coarse-dsP,0)
    def norms(a):return np.linalg.norm(a,axis=1)
    maxerr=lambda x:float(norms(x).max())
    traction=raw[:,2]
    force=I.sum(0)
    assert np.allclose(force[:3],[summary['impulse_'+a] for a in 'xyz'],atol=1e-6,rtol=1.e-9)
    assert abs(force[22])<1.e-7
    assert abs(force[20]+force[21]-force[14])<1.e-6
    assert abs(force[10]+force[11]-.5*(force[8]+force[9]))<1.e-5
    assert maxerr(line)<1.e-3
    norm=M*summary['travel_m'];assert norm>0
    active=int(raw[:,23].sum())
    ok=all(base[q] for q in ['complete','speed_ok','upright']) and not base['route'] and not base['nonconv']
    # Summed positive/negative horizontal force is a propulsion/braking impulse, not a maximal capability.
    j_forward=np.add.reduceat(np.maximum(raw[:,0],0.),begins)*dt
    j_back=np.add.reduceat(np.minimum(raw[:,0],0.),begins)*dt
    np.savez_compressed(data,columns=NAMES,steps=widths,integrated=I,post=time0,P=P,H=H,com=COM,
            impulses=impulses,moments=tau,sampled=coarse,forward=j_forward,back=j_back)
    result=dict(label=ident,key=k,control=c,contact=gnd,valid=bool(ok),steps=len(raw),time_s=summary['time_s'],D=summary['travel_m'],
              frames=len(trace),windows=len(I),points=active,P_max_Ns=maxerr(line),H_max_Nms=maxerr(rot),
              P_rel=maxerr(line)/(M*5.56),H_rel=maxerr(rot)/(M*5.56*2.6),P_5ms_max=maxerr(dsP-impulses),H_5ms_max=maxerr(dsH-tau),
              approx_Ns=maxerr(bad),approx_dv=maxerr(bad)/M,
              Fmax_BW=traction.max()/(M*9.81),asampled_BW=traction[::50].max()/(M*9.81),outside=force[15]/force[14],
              slip_before=force[16]/force[14],slip_after=force[17]/force[14],above_before=force[18]/force[14],above_after=force[19]/force[14],
              work_before=force[8]/norm,work_after=force[9]/norm,work_center=(force[10]+force[11])/norm,
              added=force[10]/norm,lost=-force[11]/norm,normal=force[12]/norm,nonfoot_Ns=force[22],
              positive_act=next((a['positive'] for a in target['windows'] if a['window']=='full'),None),
              vertical_extent=np.ptp(COM[:,2]),com_drift=np.ptp(COM[:,1]),forward_Ns=j_forward.sum(),braking_Ns=-j_back.sum(),
              sig=sig,sha256_tick=raw_digest,history=sha(data),elapsed=time.perf_counter()-start)
    writej(rep,result)
    print(ident,'P',result['P_max_Ns'],'H',result['H_max_Nms'],'slip',result['slip_after'],'signed',result['work_center'],flush=True)
    return result
def main(n,preview):
    t=time.perf_counter();p=plan();fb.set_reference()
    jobs=p['schedule']
    if preview:jobs=[jobs[0],jobs[3]]
    with Meter('ground_probe' if preview else 'ground',.5) as m,ThreadPoolExecutor(n) as pool:
        m.stage='audit'
        records=list(pool.map(trial,jobs))
    if preview:return
    assert len(records)==32
    table(OUT/'balance.csv',records)
    keys=('slip_before','slip_after','above_after','work_center','normal','forward_Ns','braking_Ns','Fmax_BW','com_drift','vertical_extent')
    index={(r['key'],r['control'],r['contact']):r for r in records}
    pairs=[]
    for a in records:
        b=index['Stan-H0',a['control'],a['contact']]
        if a['key']=='Stan-H0' or not a['valid'] or not b['valid']:continue
        pairs.append(dict(key=a['key'],control=a['control'],contact=a['contact'],**{q:a[q]-b[q] for q in keys}))
    table(OUT/'paired.csv',pairs)
    d=dict(n=len(records),pairs=len(pairs),valid=sum(a['valid'] for a in records),
        **{key:sum(r[key] for r in records) for key in ['steps','points','frames','windows']},
        **{key:max(r[key] for r in records) for key in ['P_max_Ns','H_max_Nms','P_rel','H_rel','P_5ms_max','H_5ms_max','approx_dv']},
        protocol=sha(OUT/'protocol.json'),elapsed=time.perf_counter()-t)
    writej(OUT/'summary.json',d);checkpoint('ground_balance',**d);print(d)
if __name__=='__main__':
    a=ArgumentParser();a.add_argument('--threads',type=int,default=4);a.add_argument('--preview',action='store_true')
    v=a.parse_args();main(v.threads,v.preview)
