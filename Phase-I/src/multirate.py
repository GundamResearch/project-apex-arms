"""Integration sensitivity under fixed physical control delays and update intervals."""
from common import *
from concurrent.futures import ThreadPoolExecutor,as_completed
from monitor import Meter
from argparse import ArgumentParser
from hashlib import sha256
import feedback as fb
import tempfile, gzip, subprocess, re
OUT=RES/'multirate'
CODES=['S4','G19']
STEPS=[100,50,25]
def panel():
    return ['Stan-H0','NR30-H0','MD3TC5-H0','MD5TC2-C2']
def sources(k,control,g,mode):
    name='_'.join([k,'P00',g,mode])
    if k in ['Stan-H0','NR30-H0']:
        origin=RES/'factorial/ode'/name
        previous=origin if control=='S4' else RES/'feedback_cross/ode'/name
    else:
        folder=RES/('trichannel/verification' if 'TC' in k else 'respace/validation')
        origin=folder/'ode'/name
        previous=origin if control=='S4' else folder/'G19'/name
    return origin,previous
def run(setup,case_root=OUT,equivalent=False):
    k,control,g,mode,us=setup
    exe=ROOT/'third_party'/f'multirate_{g}_{mode}.exe'
    prefix='_'.join([k,control,g,mode,str(us)])
    dest=case_root/'runs'/prefix
    origin,previous=sources(k,control,g,mode)
    ref=readj(previous/'meta.json');ref=ref.get('summary',ref)
    xml=gzip.decompress((origin/'configuration.xml.gz').read_bytes())
    if equivalent:
        # Simulation.cpp recognizes either ERP/CFM or the corresponding linear stiffness/damping.
        # No contact property is replaced. Those terms were already read as stiffness/damping.
        assert xml.count(b' ERP="0.2"')==xml.count(b' CFM="1e-10"')==1
        xml=xml.replace(b' ERP="0.2"',b' SpringConstant="20000000000000"')
        xml=xml.replace(b' CFM="1e-10"',b' DampingConstant="8000000000"')
    dt=us/1000000.
    if us!=100:
        xml,n=re.subn(rb' IntegrationStepSize="[^"]+"',f' IntegrationStepSize="{dt:.17g}"'.encode(),xml)
        assert n==1
    assert abs(float(re.search(rb' IntegrationStepSize="([^"]+)"',xml).group(1))-dt)<1.e-14
    buf=np.r_[fb.BASE_T,4.,.04,.05,.024,.10,fb.WT,fb.BINS.ravel()].astype('<f8').tobytes() if control=='G19' else b''
    stamp=sha256(sha(exe).encode()+xml+buf).hexdigest()
    meta=dest/'meta.json'
    if meta.is_file() and readj(meta)['fingerprint']==stamp:return readj(meta)
    dest.mkdir(exist_ok=True,parents=True)
    t0=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=W,prefix='dt_') as tmp:
        w=Path(tmp);(w/'src.xml').write_bytes(xml)
        if buf:(w/'feedback.f64').write_bytes(buf)
        if mode=='local':(w/'trace.flag').write_text(str(5000//us))
        pr=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=w,capture_output=True,
            check=True,env=dict(os.environ,APEX_CONE_EPS='1e-11'),timeout=700)
        log=pr.stdout+pr.stderr
        (dest/'solver.log').write_bytes(log)
        report={s:float(v) for s,v in readtab(w/'summary.csv')[0].items()}
        invalid=sum(len(p.read_text().splitlines()) for p in w.glob('*_invalid.txt'))
        nc=0;res=0.;feedback=None
        if g=='disk':
            disk=readtab(w/'disk.csv')[0]
            nc=int(disk['nonconv']);res=float(disk['relative_residual'])
        if control=='G19':
            feedback={s:float(v) for s,v in readtab(w/'control.csv')[0].items()}
            assert feedback['lag_updates']==25 and feedback['updates']==(int(report['steps'])-1)//(2000//us)+1
            assert feedback['max_abs_delta']<=.10000001
        extra={}
        if mode=='local':
            z=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
            names=[v.split()[1] for v in (w/'layout.txt').read_text().splitlines() if v.startswith('body ')]
            states=z[:,1:274].reshape(-1,21,13)
            reference=np.load(previous/'trace.npz')
            a=states[:,names.index('Trunk'),:3];b=reference['states'][:,list(reference['bodies']).index('Trunk'),:3]
            if us==100:assert np.array_equal(states,reference['states']),(k,control,g,us)
            keep=(z[:,0]>=reference['time'][0])&(z[:,0]<=reference['time'][-1])
            tt=z[keep,0]
            f=np.column_stack([np.interp(tt,reference['time'],b[:,i]) for i in range(3)])
            diff=np.linalg.norm(a[keep]-f,axis=1)
            for tm in [1.,2.,10.]:
                idx=tt<=tm+1.e-5
                extra['max_shift_'+str(int(tm))]=float(diff[idx].max()) if idx.any() else -1.
            extra['comparison_s']=float(tt[-1]);extra['above10cm_s']=float(tt[diff>.1][0]) if (diff>.1).any() else -1.
            np.savez_compressed(dest/'sample.npz',time=z[:,0],trunk=a,stress=z[:,274:280],grf=z[:,280:290])
    peak=max(report[f'peak{j}'] for j in range(6))
    if us==100:
        assert abs(peak-ref['peak_MPa'])<1.e-7 and int(report['steps'])==int(ref['steps']) and abs(report['travel_m']-ref['travel_m'])<1.e-8,(prefix,peak,ref['peak_MPa'])
    complete=bool(report['time_s']>=10-.02*dt and not report['invalid'] and b'Failed' not in log)
    upright=bool(report['min_z']>=2. and report['max_sin_pitch']<.38 and report['min_vx']>0 and report['max_abs_y']<=1.05)
    speed=abs(report['mean_mps']/5.56-1.)<=.03
    qualify=complete and upright and speed and not invalid and not nc and peak<=100.
    v=dict(key=k,control=control,contact=g,mode=mode,us=us,fingerprint=stamp,config=sha256(xml).hexdigest(),initial=origin.relative_to(ROOT).as_posix(),
        seconds=time.perf_counter()-t0,peak=peak,base=ref['peak_MPa'],complete=complete,upright=upright,speed_ok=speed,matched=speed,
        route=invalid,nonconv=nc,residual=res,passed=qualify,**report,**extra)
    if feedback is not None:writej(dest/'feedback.json',feedback)
    writej(meta,v)
    return v
def group(rows):
    result=[]
    index={(r['key'],r['control'],r['us'],r['contact'],r['mode']):r for r in rows}
    assert len(index)==len(rows)
    for k,c,step in sorted(set(key[:3] for key in index)):
        parts=[index[k,c,step,g,m] for g in ['box','disk'] for m in ['published','local']]
        assert len(set(v['config'] for v in parts))==1
        assert all(abs(q['travel_m']-r['travel_m'])<1.e-8 for q,r in [parts[:2],parts[2:]] if q['complete'] and r['complete'])
        result.append(dict(key=k,control=c,us=step,complete=all(r['complete'] and r['upright'] and not r['route'] for r in parts),
            qualified=all(r['passed'] for r in parts),nonconv=sum(r['nonconv'] for r in parts),max_MPa=max(r['peak'] for r in parts),
            elapsed_s=min(r['time_s'] for r in parts),box_speed=parts[1]['mean_mps'],disk_speed=parts[3]['mean_mps'],
            common_records_min_s=min(r['comparison_s'] for r in parts[1::2]),max_1s_mm=max(r['max_shift_1'] for r in parts[1::2])*1e3,
            max_2s_mm=max(r['max_shift_2'] for r in parts[1::2])*1e3,
            time_first10cm_s=min([r['above10cm_s'] for r in parts[1::2] if r['above10cm_s']>0] or [-1.])))
    return result
def main(threads,klist):
    fb.set_reference()
    t=time.perf_counter();allruns=[]
    keys=panel()+klist;assert len(set(keys))==len(keys)
    cfg=dict(specimens=keys,controls=CODES,dt_us=STEPS,intervention='dt only',delay_ms=50,tc_ms=24,update_us=2000,
       ground='P00',reference=sha(fb.DATA),executables={v.name:sha(v) for v in sorted((ROOT/'third_party').glob('multirate*.exe'))})
    assert len(cfg['executables'])==4
    writej(OUT/'protocol.json',cfg)
    checkpoint('multirate_trial',sha=sha(OUT/'protocol.json'))
    with Meter('multirate',1.) as m,ThreadPoolExecutor(threads) as pool:
        for step in STEPS:
            m.stage=str(step)
            trials=[(k,c,g,mode,step) for k in keys for c in CODES for g in ['box','disk'] for mode in ['published','local']]
            rt=list(pool.map(run,trials))
            allruns+=rt
            table(OUT/f'runs{step}.csv',rt,keys=list(dict.fromkeys(k for v in rt for k in v)))
            pairs=group(allruns)
            table(OUT/'groups.csv',pairs)
            print(step,'us',len(rt),'pass',sum(r['qualified'] for r in pairs if r['us']==step),'nonconv',sum(r['nonconv'] for r in rt),flush=True)
    s=dict(n=len(allruns),steps=int(sum(r['steps'] for r in allruns)),duration=time.perf_counter()-t,nonconv=sum(v['nonconv'] for v in allruns),
        base_error=max(abs(v['peak']-v['base']) for v in allruns if v['us']==100),passed=[sum(v['qualified'] for v in pairs if v['us']==u) for u in STEPS],
        all_steps=[k+'_'+c for k in keys for c in CODES if all(r['qualified'] for r in pairs if r['key']==k and r['control']==c)])
    writej(OUT/'summary.json',s);checkpoint('multirate',**s);print(s)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--threads',type=int,default=6);p.add_argument('--extra',nargs='*',default=[])
    a=p.parse_args();main(a.threads,a.extra)