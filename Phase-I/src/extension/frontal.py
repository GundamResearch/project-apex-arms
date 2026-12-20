"""An engineering counterfactual. Two finite internal joint moments, no trunk-world connection."""
from plan12 import *
import launch,argparse,functools,statistics
from monitor import Meter
from concurrent.futures import ThreadPoolExecutor,as_completed
from scipy.spatial.transform import Rotation
BASE=RES/'frontal';BIN=ROOT/'build/frontal'
PERIOD=1.0597265706720738
digest=lambda x:hashlib.sha256(x).hexdigest()
def convert(xml):
    # Keep the existing flexion axis at release. Axis one is attached to the trunk
    # and orthogonalized using the actual orientation, not the sagittal projection.
    a=ET.fromstring(xml)
    assert a.find("JOINT[@ID='TrunkFloatingHinge']") is None
    for k in ['Left','Right']:
        j=a.find("JOINT[@ID='"+k+"HipJoint']")
        assert j.get('Type')=='Hinge'
        r=dict(j.attrib)
        assert set(r)==set('Body1ID Body2ID ID ParamHiStop ParamLoStop Type HingeAnchor HingeAxis Body2HingeAnchor Body2HingeAxis StartAngleReference'.split()),r
        assert r['HingeAxis'].startswith('Trunk ') and r['Body1ID']=='Trunk'
        q=nvec(r['HingeAxis'][6:]);q=q/np.linalg.norm(q)
        v=np.array([1.,0.,0.])-q[0]*q;v/=np.linalg.norm(v)
        assert abs(q@v)<1.e-13
        j.attrib.clear()
        j.attrib.update({k:r[k]for k in ('ID','Body1ID','Body2ID')})
        j.attrib.update(Type='Universal',UniversalAnchor=r['HingeAnchor'],
         UniversalAxis1='Trunk '+' '.join('%.17g'%u for u in v),UniversalAxis2=r['HingeAxis'],
         StartAngleReference1='0',ParamLoStop1='-15d',ParamHiStop1='15d',StartAngleReference2=r['StartAngleReference'],
         ParamLoStop2=r['ParamLoStop'],ParamHiStop2=r['ParamHiStop'])
    return ode.to_bytes(ET.ElementTree(a))
@functools.lru_cache(None)
def template():
    src=RES/'factorial/ode/Stan-H0_P00_box_local/trace.npz'
    with np.load(src)as z:
        t=z['time'];tr=z['states'][:,list(z['bodies']).index('Trunk')]
    ref=np.array([np.interp(PERIOD*(np.arange(1,8)[:,None]+(np.arange(512)+.5)/512),t,tr[:,i]).mean(0) for i in [1,8]]).T
    ref[:,0]-=ref[:,0].mean();ref[:,1]-=ref[:,1].mean()
    return ref.astype('<f8').tobytes()
@functools.lru_cache(None)
def old_input():return (RES/'hip/input.f64').read_bytes()
@functools.lru_cache(None)
def parent(num):
    if not num:return np.zeros(15)
    q=readtab(RES/'hip/genomes.csv')[num-1];assert int(q['num'])==num
    return np.array([float(q[f'x{i}'])for i in range(15)])
def params(K=900.,D=40.,limit=40.,phase=0.,narrow=0.,swing=0.,feed=0.,hold=None,move=None):
    # K,D and limit use kilo-units at the human interface.
    out=np.zeros(40)
    out[:8]=[PERIOD,K*1.e3,D*1.e3,limit*1.e3,phase,narrow,swing,feed]
    if hold is not None:out[8:14]=hold
    if move is not None:out[14:20]=move
    out[20]=.19;out[36:39]=[1.,25.,50.]
    return out
def write_params(x):return np.asarray(x,dtype='<f8').tobytes()
def item(stage,index,c=None,H=None,target=4.,model='Stan-H0',band='P',law='box',mode='original',record=False):
    if H is None:H=np.zeros(15)
    return dict(stage=stage,index=index,c=c,H=H,target=target,model=model,band=band,law=law,mode=mode,record=record)
@functools.lru_cache(None)
def follow_bytes():
    d=BASE/'record'/'00000_Stan-H0_P_box_original'
    buf=gzip.decompress((d/'pins.f64.gz').read_bytes())
    assert len(buf)==100001*28*8
    return buf
def pad_patch(xml,b,a,modes):
    # Perturb only the massless pad contact points. Zero vertical displacement
    # in the release pose, to preserve each contact depth, stiffness and preload.
    if not np.any(modes):return xml
    A=ET.fromstring(xml)
    mat=launch.initial(b,a)[6];names=[k.get('ID')for k in A.findall('BODY')]
    rx,ry,base,side,skew,taper=map(float,modes)
    altered=0
    for n,sgn in [('Left',1.),('Right',-1.)]:
        key=n+'PesDigits';rot=mat[names.index(key)]
        for e in A.findall('GEOM'):
            z=e.get('ID')
            if not z.startswith(n+'FootDigit'):continue
            assert e.get('Position').startswith(key+' ')
            xyz=nvec(e.get('Position').split(' ',1)[1])
            u,w=xyz[:2];w*=sgn
            delta=np.array([base+rx*u+skew*w,sgn*(side+ry*w+taper*u),0.])
            assert np.linalg.norm(delta)<.21
            new=xyz+rot.T@delta
            assert abs((rot@(new-xyz))[2])<1.e-12
            e.set('Position',key+' '+' '.join('%.17g'%x for x in new));altered+=1
    assert altered==24
    return ode.to_bytes(ET.ElementTree(A))
def solve(opts):
    t0=time.perf_counter();o=opts
    stage=o['stage'];b=o['model'];a=o['band'];law=o['law'];m=o['mode'];i=o['index'];time_limit=float(o['target'])
    name=f'{i:05}_{b}_{a}_{law}_{m}';folder=BASE/stage/name
    folder.mkdir(exist_ok=True,parents=True)
    h=np.asarray(o['H']);c=o['c']
    raw,start=launch.prescribe(b,a,h[:3])
    stride='pin' in o
    rec_target=stride and o['pin'][0]==0
    if stride:
        fr=write_params(o['pin'])+(b'' if rec_target else follow_bytes())
        if rec_target:
            assert b=='Stan-H0' and a=='P' and law=='box' and np.all(h==0)
            xml=gzip.decompress((RES/'factorial/ode/Stan-H0_P00_box_local/configuration.xml.gz').read_bytes())
        else:xml=raw
    elif c is not None:
        xml=convert(raw);fr=write_params(c)+template()
    else:xml=raw;fr=b''
    if 'pad' in o:xml=pad_patch(xml,b,a,o['pad'])
    posture=old_input()+write_params(h[3:])
    exe=(ROOT/'build/stride' if stride else BIN)/f'{m}_{law}.exe';v=sha(exe)
    fingerprint=digest(xml+fr+posture+v.encode()+str(time_limit).encode()+str(bool(o['record'])).encode())
    file=folder/'audit.json'
    if file.is_file():
        rec=readj(file)
        assert rec['record']==fingerprint,(name,'changed experiment')
        return rec
    with tempfile.TemporaryDirectory(prefix='front_',dir=W)as td:
        td=Path(td);(td/'trace.flag').write_text('50');(td/'src.xml').write_bytes(xml)
        (td/'posture.f64').write_bytes(posture)
        if fr:(td/('follow.f64'if stride else 'frontal.f64')).write_bytes(fr)
        env=dict(os.environ,APEX_CONE_EPS='1e-11',APEX_BOX_FULL='1',APEX_RETRY_ON='1')
        y=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit',str(time_limit),'--runTimeLimit','2'],cwd=td,capture_output=True,timeout=490,env=env)
        lg=y.stdout+y.stderr;(folder/'solver.log').write_bytes(lg)
        assert y.returncode==0,(name,lg[-360:])
        read=lambda n:{k:float(v)for k,v in readtab(td/(n+'.csv'))[0].items()}
        z=read('summary');di=read('posture');assert di['max_delta']<=.150000001
        joint=read('frontal')if fr and not stride else {}
        arr=np.fromfile(td/'motion.f64','<f8').reshape(-1,292)
        names=[q.split()[1] for q in (td/'layout.txt').read_text().splitlines() if q.startswith('body ')]
        trial=arr[:,1:274].reshape(-1,21,13);tr=trial[:,names.index('Trunk')]
        if stride:
            q=readtab(td/'follow.csv');assert len(q)==8 and all(int(r['steps'])==z['steps']for r in q)
            shutil.copyfile(td/'follow.csv',folder/'follow.csv')
            if rec_target:
                assert (td/'follow_out.f64').stat().st_size==int(z['steps'])*28*8
                (folder/'pins.f64.gz').write_bytes(gzip.compress((td/'follow_out.f64').read_bytes(),compresslevel=2,mtime=0))
                fb=np.zeros((len(tr),0))
            else:
                fb=np.fromfile(td/'follow_out.f64','<f8').reshape(-1,44)
                assert len(fb)==len(tr)
            assert all(float(r['peak_Nm'])<=1000.*float(o['pin'][12+int(r['joint'])%4])+.0001 for r in q)
            high=lambda k:max(float(a[k])for a in q)
            total=lambda k:sum(float(a[k])for a in q)
            joint=dict(pos_l=total('pos_J'),net_l=total('net_J'),max_Nm=high('peak_Nm'),max_kW=high('max_power_W')/1000.,
                power_check=high('net_pair_power_error'),clip_fraction=total('clip_fraction')/8.,fd_error=high('max_angle_increment_error'),angle_rate_diff=high('rate_error'),
                angle_mismatch=high('angle_tracking_max'),increment_error_J=high('kinematic_L1_J'))
            assert joint['angle_rate_diff']<1e-6 and joint['power_check']<1e-5
        elif fr:
            fb=np.fromfile(td/'frontal_out.f64','<f8').reshape(-1,28)
            assert len(fb)==len(tr)and joint['steps']==z['steps']
            assert abs(joint['max_Nm'])<=float(c[3])+.00001
        else:fb=np.zeros((len(tr),0))
        if m=='balanced':assert float(readtab(td/'wrench_summary.csv')[0]['error_Nm'])<1e-5
        wrong=sum(len(p.read_text().splitlines()) for p in td.glob('*_invalid.txt'))
        nc=0;repairs=0;max_res=0.;retry=0
        if law=='disk':
            info=read('disk')
            nc=int(info['nonconv']);max_res=info['relative_residual'];retry=int(info.get('samples',0))
            shutil.copyfile(td/'disk.csv',folder/'disk.csv')
            if retry:
                for p in list(td.glob('contact_*.bin'))+list(td.glob('exception.dat')):shutil.copyfile(p,folder/p.name)
        else:
            corr=readtab(td/'box.csv');repairs=len(corr)
            assert repairs==lg.count(b'LCP internal error')
            if corr:
                max_res=max(float(e['repaired'])for e in corr)
                assert max_res<1e-12 and max(float(e['after_free'])for e in corr)<1e-7
                shutil.copyfile(td/'box.csv',folder/'box.csv')
                for x in ['events.bin','systems.bin']:(folder/(x+'.gz')).write_bytes(gzip.compress((td/x).read_bytes(),compresslevel=3,mtime=0))
        (folder/'bins.csv.gz').write_bytes(gzip.compress((td/'bins.csv').read_bytes(),compresslevel=4,mtime=0))
        writej(folder/'commands.json',o)
        if joint:writej(folder/'actuators.json',joint)
        if o['record']or z['time_s']>=9.99999:
            (folder/'configuration.xml.gz').write_bytes(gzip.compress(xml,mtime=0))
            np.savez_compressed(folder/'trace.npz',time=arr[:,0],bodies=names,states=trial,grf=arr[:,280:290],stress=arr[:,274:280],energy=arr[:,290:],drive=fb)
        else:
            np.savez_compressed(folder/'sample.npz',time=arr[::4,0],trunk=tr[::4],drive=fb[::4])
    rot=Rotation.from_quat(tr[:,3:7],scalar_first=True).as_matrix()
    r0=launch.initial(b,a)[6][0]
    lateral=rot@r0[1];angle=np.degrees(np.arctan2(np.hypot(lateral[:,0],lateral[:,2]),lateral[:,1]))
    bad=(angle>20)|(abs(tr[:,1])>1.05)|(tr[:,2]<2)|(tr[:,7]<=0)|(abs(rot[:,2,0])>=.38)
    dur=z['time_s'];post=arr[bad,0][0]if bad.any()else dur;speed=z['mean_mps']
    complete=bool(dur>=time_limit-1e-9 and not z['invalid'] and b'Failed'not in lg)
    stable=bool(not bad.any() and z['min_z']>=2 and z['max_sin_pitch']<.38 and z['min_vx']>0 and z['max_abs_y']<=1.05)
    fit=abs(speed/5.56-1.)<=.03
    ok=complete and stable and fit and not nc and not wrong
    peak=max(z[f'peak{j}']for j in range(6))
    score=post+.2*dur-.25*angle.mean()/20-.2*abs(tr[:,1]).mean()-.2*abs(speed/5.56-1)-.10*di['rms']-bool(nc or wrong)
    rec=dict(stage=stage,id=name,number=i,model=b,band=a,law=law,mode=m,record=fingerprint,engine=v,xml=digest(xml),duration=time_limit,seconds=dur,steps=int(z['steps']),complete=complete,
        speed=speed,matched=fit,posture=post,stable=stable,peak=peak,success=bool(ok),under=bool(ok and peak<=100.),score=score,angle_max=angle.max(),angle_mean=angle.mean(),
        y_max=z['max_abs_y'],y_mean=np.abs(tr[:,1]).mean(),min_z=z['min_z'],min_vx=z['min_vx'],pitch=z['max_sin_pitch'],travel=z['travel_m'],peak_bw=z['peak_N_BW'],KE=start['E0'],rel_error=start['err'],
        muscle_J=z['mechanical_J'],metabolic_J=z['metabolic_J'],pos_J=joint.get('pos_l',0)+joint.get('pos_r',0),net_J=joint.get('net_l',0)+joint.get('net_r',0),
        max_rad=joint.get('max_q',0),torque_Nm=joint.get('max_Nm',0),power_kW=joint.get('max_kW',0),power_error=joint.get('power_check',0),
        clip=joint.get('clip_fraction',0),axis_error=joint.get('axis_error',0),fd=joint.get('fd_error',0),rerr=joint.get('angle_rate_diff',0),route=wrong,retry=retry,nonconv=nc,
        repairs=repairs,residual=max_res,stop=' '.join(q for q in lg.decode(errors='replace').splitlines()if 'Failed'in q),elapsed=time.perf_counter()-t0)
    writej(file,rec);return rec
def run(items,n,stage,show=True):
    out=[];tic=time.perf_counter()
    with Meter('frontal_'+stage,2.)as meter,ThreadPoolExecutor(n)as pool:
        meter.stage=stage
        for task in as_completed([pool.submit(solve,o)for o in items]):
            v=task.result();out.append(v)
            if show:print(v['id'],*[round(v[q],5) for q in ['posture','seconds','speed','angle_max','max_rad','power_kW','pos_J','axis_error','fd','rerr']],v['route'],v['nonconv'],v['success'],v['stop'][-70:],flush=True)
    out.sort(key=lambda r:r['id']);table(BASE/(stage+'.csv'),out)
    totals=dict(n=len(out),steps=sum(r['steps']for r in out),valid=sum(r['success']for r in out),elapsed=time.perf_counter()-tic)
    checkpoint('frontal_'+stage,**totals);print(stage,totals,flush=True)
    return out
def probe(n):
    options=[None,params(1200,60),params(500,35),params(2200,86),params(900,47,narrow=.065),
             params(1250,55,narrow=.04,swing=.04,move=[.8,.16,0.,0.,-.13,-.23])]
    items=[item('probe',i,c,record=True,law=l)for i,c in enumerate(options)for l in ('box','disk')]
    recs=run(items,n,'probe')
    for r in recs:
        if r['number']!=0:continue
        ref=RES/'world/free'/('Stan-H0_S4_'+r['law'])/'trace.npz'
        a=np.load(BASE/'probe'/r['id']/'trace.npz');b=np.load(ref)
        assert np.array_equal(a['states'],b['states']) and np.array_equal(a['energy'],b['energy'])
    print('Unchanged joint controls confirmed against archived release.',flush=True)
if __name__=='__main__':probe(int(sys.argv[1])if len(sys.argv)>1 else 4)
