"""New held-out integrations. Resumes by fingerprint. No updates to phase-I evidence."""
from plan12 import *
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor,as_completed
from monitor import Meter
from box_review import trace
import path_audit as pa
sys.path.insert(0,str(ROOT/'tests'))
import box_kkt as kk
R=OUT
kk.OUT=R
def CODE(b):return hashlib.sha256(b).hexdigest()
def solve(job):
    dest=R/'runs'/job['trial'];dest.mkdir(exist_ok=True,parents=True)
    us=job['us'];box=job['contact']=='box';local=job['mode']=='local'
    xml=gzip.decompress((ROOT/job['src']/'configuration.xml.gz').read_bytes());assert CODE(xml)==job['source_sha']
    stamp=CODE(xml+job['exe_sha'].encode()+job['trial'].encode())
    meta=dest/'meta.json'
    if meta.exists() and readj(meta)['fingerprint']==stamp:return readj(meta)
    t0=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=W,prefix='f12_')as tmp:
        w=Path(tmp);(w/'src.xml').write_bytes(xml)
        if local:(w/'trace.flag').write_text(str(int(5000//us)))
        extra=local and job['arm']=='N'and (int(job['case'][1:])-1)%4==0 and job['body']in 'SLB'
        if extra:(w/'axes.flag').touch()
        env=dict(os.environ,APEX_CONE_EPS='1e-11',APEX_BOX_FULL='1')
        env.pop('APEX_BOX_PASSIVE',None)
        p=subprocess.run([ROOT/job['binary'],'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=w,capture_output=True,env=env,timeout=1950)
        log=p.stdout+p.stderr;(dest/'solver.log').write_bytes(log)
        assert p.returncode==0,(job,log[-400:])
        report={a:float(b)for a,b in readtab(w/'summary.csv')[0].items()}
        if extra:
            from margin_capture import resolve,matrix
            count=int(report['steps'])
            assert (w/'axes.f64').stat().st_size==count*6*19*8 and count>=20000
            raw=np.fromfile(w/'axes.f64',dtype='<f8',count=20000*6*19).reshape(20000,6,19)
            order=readj(RES/'paired_segments/summary.json')['order']
            assert [s.split()[1]for s in(w/'layout.txt').read_text().splitlines()if s.startswith('shaft ')]==order
            err=0.
            for j in [0,2,3,5]:
                v,_=matrix(ET.fromstring(xml),order[j])
                err=max(err,float(abs(raw[:,j,15:19]-resolve(raw[:,j,:],v)[:,1,:]).max()))
            assert err<1.e-4
            loads=raw[:,[0,2,3,5],15:19].copy()
            np.savez_compressed(dest/'loads.npz',wrench=loads,order=np.array(order)[[0,2,3,5]])
            writej(dest/'wrench.json',dict(sha=sha(dest/'loads.npz'),samples=20000,
              raw=CODE(raw.tobytes()),discrepancy=err,trial=job['trial']))
        bins=readtab(w/'bins.csv')
        assert len(bins)==int(report['steps'])//(250000//us)
        (dest/'bins.csv.gz').write_bytes(gzip.compress((w/'bins.csv').read_bytes(),compresslevel=3,mtime=0))
        invalid=sum(len(p.read_text().splitlines()) for p in w.glob('*_invalid.txt'))
        nc=0;res=0.;repairs=0
        if box:
            rec=readtab(w/'box.csv')
            repairs=len(rec);assert repairs==log.count(b'LCP internal error')
            (dest/'box.csv').write_bytes((w/'box.csv').read_bytes())
            if repairs:
                for name in ['events.bin','systems.bin']:
                    (dest/(name+'.gz')).write_bytes(gzip.compress((w/name).read_bytes(),compresslevel=2,mtime=0))
                res=max(float(a['repaired']) for a in rec)
                assert res<=1.e-12 and max(float(a['after_free']) for a in rec)<=1.e-7
        else:
            disk=readtab(w/'disk.csv')[0]
            nc=int(disk['nonconv']);res=float(disk['relative_residual'])
            (dest/'disk.csv').write_bytes((w/'disk.csv').read_bytes())
        peak=max(report[f'peak{j}'] for j in range(6))
        complete=bool(report['time_s']>=10-us*2.e-8 and not report['invalid'] and b'Failed' not in log)
        upright=bool(report['min_z']>=2. and report['max_sin_pitch']<.38 and report['min_vx']>0 and report['max_abs_y']<=1.05)
        speed=abs(report['mean_mps']/5.56-1.)<=.03
        valid=complete and upright and speed and not invalid and not nc
        if local:
            z=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
            layout=(w/'layout.txt').read_text().splitlines()
            names=[x.split()[1]for x in layout if x.startswith('body ')]
            bones=[x.split()[1]for x in layout if x.startswith('shaft ')]
            if (valid and peak<=100.) or (job['arm']=='N'and job['body']=='B')or (job['arm']=='N' and job['case'] in ['P01','Q01','P02','P03','P04']):trace(dest,z,names,bones)
            z=z[::4]
            np.savez_compressed(dest/'sample.npz',time=z[:,0],trunk=z[:,1:274].reshape(-1,21,13)[:,names.index('Trunk'),:3],stress=z[:,274:280],grf=z[:,280:290])
        row=dict(**job,**report,fingerprint=stamp,config=CODE(xml),peak=peak,complete=complete,upright=upright,speed_ok=speed,
                 comparable=valid,qualified=valid and peak<=100.,repairs=repairs,matrix=box,route=invalid,nonconv=nc,residual=res,bins=len(bins),elapsed_s=time.perf_counter()-t0)
    writej(meta,row);return row
