"""Determine reaction torques and remove the one trunk-to-world constraint, all else byte-for-byte fixed."""
from ground_balance import *
import re
OUT=RES/'world'
FREE=re.compile(rb'<JOINT\b[^>]*ID="TrunkFloatingHinge"[^>]*/>')
AUX='fx fy fz tx ty tz muscle_fx muscle_fy muscle_fz muscle_tx muscle_ty muscle_tz pair_fx pair_fy pair_fz pair_tx pair_ty pair_tz angular_power constrained head_x head_y head_z tail_x tail_y tail_z'.split()
def protocol():
    v=dict(files={k:sha(ROOT/'third_party'/f'world_{k}.exe') for k in ('box','disk')},
        headers=[sha(ROOT/'src'/h) for h in ['ground_probe.h','world_probe.h']],build=sha(ROOT/'tools/build_world.py'),
        criteria=sha(ROOT/'docs/自由躯干.md'),predecessor=sha(RES/'ground/protocol.json'),extra=AUX,fields=NAMES,variants=['free','hinge'],
        schedule=readj(PW/'protocol.json')['schedule'])
    assert len(v['schedule'])==32
    # Pilot with head and tail omitted from the package's foot-only balance can terminate on contact.
    # Preserve the initial instrument description. The design and its input hashes stay fixed.
    if (OUT/'protocol.json').is_file() and len(readj(OUT/'protocol.json')['extra'])==20:
        old=readj(OUT/'protocol.json')
        for k in ['criteria','predecessor','fields','variants','schedule']:assert old[k]==v[k]
        writej(OUT/'instrument_v1.json',old)
        writej(OUT/'protocol.json',v)
        checkpoint('world_attribution',n=64,sha=sha(OUT/'protocol.json'))
    if (OUT/'protocol.json').is_file():assert readj(OUT/'protocol.json')==v
    else:writej(OUT/'protocol.json',v);checkpoint('world_lock',n=64,sha=sha(OUT/'protocol.json'))
    return v
def norm(a):return np.linalg.norm(a,axis=-1)
def big(a):return norm(a).max()
def prepare(params):
    k,c,gnd,mode=params
    ident='_'.join(params[:3])
    config,prev=timing.sources(k,c,gnd,'local')
    xml=gzip.decompress((config/'configuration.xml.gz').read_bytes())
    ctrl=np.r_[fb.BASE_T,4.,.04,.05,.024,.10,fb.WT,fb.BINS.ravel()].astype('<f8').tobytes() if c=='G19' else b''
    element=FREE.findall(xml)
    assert len(element)==1 and b'Body1ID="Trunk"' in element[0] and b'Body2ID="World"' in element[0] and b'FloatingHingeAxis="0 1 0"' in element[0]
    if mode=='free':
        new=xml.replace(element[0],b'');assert b'TrunkFloatingHinge' not in new and new.count(b'<JOINT ')==20
        xml=new
    return ident,prev,xml,ctrl
def trial(params,study=OUT,opt='world',passive=False):
    k,c,gnd,mode=params
    ident,prev,xml,ctrl=prepare(params)
    free=mode=='free';dt=.0001
    target=readj(PW/'runs'/ident/'report.json')
    exe=ROOT/'third_party'/f'{opt}_{gnd}.exe'
    sig=hashlib.sha256(xml+ctrl+sha(exe).encode()+sha(prev/'trace.npz').encode()+sha(__file__).encode()+bytes([passive])).hexdigest()
    folder=study/mode/ident;folder.mkdir(exist_ok=True,parents=True)
    out=folder/'audit.json';save=folder/'impulses.npz'
    if out.is_file() and save.is_file():
        q=readj(out)
        if q['sig']==sig and sha(save)==q['history']:return q
    t=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=W,prefix='reaction_') as td:
        w=Path(td)
        (w/'src.xml').write_bytes(xml);(w/'trace.flag').write_text('50')
        if ctrl:(w/'feedback.f64').write_bytes(ctrl)
        if passive:(w/'passive.flag').touch()
        p=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=w,
             capture_output=True,env=dict(os.environ,APEX_CONE_EPS='1e-11'),timeout=500)
        log=p.stdout+p.stderr;(folder/'solver.log').write_bytes(log);p.check_returncode()
        if free:(folder/'configuration.xml.gz').write_bytes(gzip.compress(xml,mtime=0))
        s={a:float(b) for a,b in readtab(w/'summary.csv')[0].items()}
        ground=w/'ground.f64';world=w/'world.f64'
        raw=np.fromfile(ground,'<f8').reshape(-1,len(NAMES))
        aux=np.fromfile(world,'<f8').reshape(-1,len(AUX))
        dig=[sha(ground),sha(world)]
        assert len(aux)==len(raw)==s['steps'] and np.isfinite(aux).all() and np.isfinite(raw).all()
        assert np.all(aux[:,19]==int(not free))
        assert np.max(abs(aux[:,:3]))==0
        if free:assert np.all(aux[:,:6]==0)
        nc=int(readtab(w/'disk.csv')[0]['nonconv']) if gnd=='disk' else 0
        route=sum(len(r.read_text().splitlines()) for r in w.glob('*_invalid.txt'))
        played=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
        bodies=[ln.split()[1] for ln in (w/'layout.txt').read_text().splitlines() if ln.startswith('body ')]
        shafts=[ln.split()[1] for ln in (w/'layout.txt').read_text().splitlines() if ln.startswith('shaft ')]
        samples=dict(time=played[:,0],states=played[:,1:274].reshape(-1,21,13),stress=played[:,274:280],
             grf=played[:,280:290],energy=played[:,-2:],bodies=bodies,shafts=shafts)
        if opt=='couple':
            for filename in ('couples.csv','wrench_summary.csv'):
                (folder/filename).write_bytes((w/filename).read_bytes())
        if (not free and opt=='world') or passive:
            source=prev/'trace.npz' if not free else OUT/'free'/ident/'trace.npz'
            with np.load(source) as z:
                for a in samples:assert np.array_equal(samples[a],z[a]),(a,ident)
            for tag in ('time_s','steps','travel_m','mechanical_J','metabolic_J','impulse_x','impulse_y','impulse_z'):
                if not free:assert s[tag]==target['summary'][tag]
        else:np.savez_compressed(folder/'trace.npz',**samples)
    end=np.arange(1,len(raw)+1,50)
    starts=np.r_[0,end[end<len(raw)]]
    widths=np.diff(np.r_[starts,len(raw)])
    frame=played[:,0];n=len(end)
    assert len(frame)==n and abs(frame-end*dt).max()<1e-8
    assert len(starts) in [n,n+1]
    delta=np.add.reduceat(raw,starts,axis=0)*dt
    delta[:,23]=np.rint(delta[:,23]/dt)
    dA=np.add.reduceat(aux[:,:19],starts,axis=0)*dt
    P,H,COM,M=dynamics(xml,bodies,samples['states'])
    trunk=bodies.index('Trunk')
    # Compare a world-space vector that coincides with the hinge axis at t=0.
    q0=nvec(next(b.get('Quaternion') for b in ET.fromstring(xml).findall('BODY') if b.get('ID')=='Trunk').replace('World ',''))
    R0=Rotation.from_quat(q0,scalar_first=True)
    orientations=Rotation.from_quat(samples['states'][:,trunk,3:7],scalar_first=True)
    vec=orientations.apply(R0.inv().apply([0,1,0]))
    angle=np.rad2deg(np.arctan2(np.hypot(vec[:,0],vec[:,2]),vec[:,1]))
    def over(v):
        return float(frame[angle>v][0]) if (angle>v).any() else None
    dsP=np.diff(P,axis=0);dsH=np.diff(H,axis=0)
    gravity=np.zeros_like(dsP);gravity[:,2]=-M*9.81*widths[:n]*dt
    I=delta[:n,:3]+gravity
    tau=delta[:n,3:6].copy();tau[:,:2]+=delta[:n,6:8]
    baseP=I-dsP;line=np.cumsum(baseP,0)
    coarse=raw[::50,:3]*widths[:n,None]*dt+gravity
    bad=np.cumsum(coarse-dsP,0)
    mis=tau-dsH
    world=mis+dA[:n,3:6]
    forces=world+dA[:n,9:12]
    allq=forces+dA[:n,15:18]
    def acc(a):return big(np.cumsum(a,0))
    T=np.hypot(aux[:,3],aux[:,5])
    weight=M*9.81;scale=weight*2.6
    force=delta.sum(0);distance=M*s['travel_m']
    assert distance>0. and force[14]>0
    assert abs(force[20]+force[21]-force[14])<1e-6 and abs(force[10]+force[11]-.5*(force[8]+force[9]))<1.e-5
    headtail=aux[:,20:].reshape(len(aux),2,3)
    foot=force[:3]-headtail.sum((0,1))*dt
    assert np.allclose(foot,[s['impulse_'+a] for a in 'xyz'],atol=1e-6,rtol=1e-9)
    assert np.allclose((raw[:,:3]-headtail.sum(1))[::50],played[:,280:283]+played[:,285:288],atol=1.e-7,rtol=1.e-10)
    assert big(line)<1.e-3
    assert abs(force[22]-abs(headtail[:,:,2]).sum()*dt)<1e-6
    if abs(force[22])>1.e-6:assert b'Failed due to contact abort' in log
    jplus=np.add.reduceat(np.maximum(raw[:,0],0),starts)*dt
    jminus=np.add.reduceat(np.minimum(raw[:,0],0),starts)*dt
    np.savez_compressed(save,columns=NAMES,terms=AUX[:19],steps=widths,integrated=delta,extra=dA,post=frame,P=P,H=H,com=COM,
            impulses=I,moments=tau,other=np.add.reduceat(aux[:,20:],starts,axis=0)*dt,sampled=coarse,forward=jplus,back=jminus,angle=angle,hinge_peak=np.maximum.reduceat(T,starts),
            hinge_squares=np.add.reduceat(T*T,starts)*dt)
    speed=s['travel_m']/s['time_s']
    done=s['time_s']>=9.999998 and not s['invalid'] and b'Failed' not in log
    stable=s['min_z']>=2 and s['min_vx']>0 and s['max_abs_y']<=1.05 and s['max_sin_pitch']<.38
    peak=max(s['peak'+str(i)] for i in range(6))
    valid=bool(done and stable and abs(speed/5.56-1.)<=.03 and not nc and not route)
    lines=[x for x in log.decode('utf-8','replace').splitlines() if 'Failed' in x]
    a=dict(key=k,control=c,contact=gnd,mode=mode,valid=valid,complete=bool(done),stable=bool(stable),speed=speed,peak=peak,
        no_route=not route,nonconv=nc,steps=len(raw),time_s=s['time_s'],D=s['travel_m'],min_z=s['min_z'],max_abs_y=s['max_abs_y'],
        frames=n,windows=len(delta),points=int(raw[:,23].sum()),P_max_Ns=big(line),P_rel=big(line)/(M*5.56),
        missing_Nms=acc(mis),H_max_Nms=acc(world),H_rel=acc(world)/(M*5.56*2.6),plus_muscle_Nms=acc(forces),plus_pairs_Nms=acc(allq),
        P_5ms_max=big(baseP),H_5ms_max=big(world),H_full_5ms_max=big(allq),
        approx_Ns=big(bad),approx_dv=big(bad)/M,
        hinge_rms_Nm=np.sqrt(np.mean(T*T)),hinge_max_Nm=T.max(),hinge_work_J=dA[:,18].sum(),
        hinge_fraction=np.sqrt(np.mean(T*T))/scale,tilt10=over(10.),tilt20=over(20.),tilt30=over(30.),angle_max=angle.max(),
        Fmax_BW=raw[:,2].max()/weight,sampled_BW=raw[::50,2].max()/weight,outside=force[15]/force[14],
        slip_before=force[16]/force[14],slip_after=force[17]/force[14],above_before=force[18]/force[14],above_after=force[19]/force[14],
        work_before=force[8]/distance,work_after=force[9]/distance,work_center=(force[10]+force[11])/distance,
        added=force[10]/distance,lost=-force[11]/distance,normal=force[12]/distance,nonfoot_Ns=force[22],
        vertical_extent=np.ptp(COM[:,2]),com_drift=np.ptp(COM[:,1]),forward_Ns=jplus.sum(),braking_Ns=-jminus.sum(),
        head_Ns=abs(headtail[:,0,2]).sum()*dt,tail_Ns=abs(headtail[:,1,2]).sum()*dt,work_J=s['mechanical_J'],metabolic_J=s['metabolic_J'],stop=' | '.join(lines),elapsed=time.perf_counter()-t,sig=sig,xml=hashlib.sha256(xml).hexdigest(),
        sha256_tick=dig[0],sha256_aux=dig[1],history=sha(save))
    writej(out,a)
    print(ident,mode,round(a['time_s'],3),'valid',valid,'tilt',round(a['angle_max'],4),'P',a['P_max_Ns'],'H',round(a['H_max_Nms'],3),
       round(a['plus_muscle_Nms'],3),round(a['plus_pairs_Nms'],3),'T',round(a['hinge_rms_Nm'],1),flush=True)
    return a
def run(n,preview):
    t=time.perf_counter();q=protocol();fb.set_reference()
    items=([q['schedule'][0],q['schedule'][3]] if preview else q['schedule'])
    data=[]
    with Meter('world_preview' if preview else 'world',.5) as m,ThreadPoolExecutor(n) as pool:
        for mode in q['variants']:
            m.stage=mode
            rows=list(pool.map(trial,[(*task,mode) for task in items]))
            if not preview:table(OUT/(mode+'.csv'),rows)
            data+=rows
    if preview:return
    assert len(data)==64
    controls={(r['key'],r['control'],r['contact'],r['mode']):r for r in data}
    pairs=[]
    for k,c,g in q['schedule']:
        a=controls[k,c,g,'hinge'];f=controls[k,c,g,'free']
        assert a['xml']!=f['xml']
        b=controls['Stan-H0',c,g,'hinge']
        if not (a['valid'] and b['valid']) or k=='Stan-H0':continue
        fields=('slip_before','slip_after','above_after','work_center','normal','forward_Ns','braking_Ns','Fmax_BW','com_drift','vertical_extent','hinge_rms_Nm')
        pairs.append(dict(key=k,control=c,contact=g,**{v:a[v]-b[v] for v in fields}))
    table(OUT/'paired.csv',pairs)
    v=dict(n=len(data),pairs=len(pairs),valid=[sum(r['valid'] for r in data if r['mode']==a) for a in q['variants']],
        **{key:sum(r[key] for r in data) for key in ['steps','points','frames','windows','nonconv']},
        **{key:max(r[key] for r in data) for key in ['P_max_Ns','H_max_Nms','P_rel','H_rel','P_5ms_max','H_5ms_max','approx_dv','plus_pairs_Nms']},
        protocol=sha(OUT/'protocol.json'),elapsed=time.perf_counter()-t)
    writej(OUT/'summary.json',v);checkpoint('world',**v);print(v)
if __name__=='__main__':
    a=ArgumentParser();a.add_argument('--threads',type=int,default=4);a.add_argument('--preview',action='store_true')
    v=a.parse_args();run(v.threads,v.preview)
