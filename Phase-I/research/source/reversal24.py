"""Post-selection P32 analysis. Same binary, same initial state, 3 time steps."""
from motion24 import *
import re
REV=OUT/'reversal24'
def integrate24b(job,us):
    stem=job['trial']+'_'+str(us)
    dst=REV/stem
    dst.mkdir(parents=True,exist_ok=True)
    meta=dst/'meta.json'
    xml=gzip.decompress(path24(job['stem']).read_bytes())
    assert dig(xml)==job['source_sha']
    if us!=100:
        xml=base.proc(xml,'K')
        xml,c=re.subn(rb' IntegrationStepSize="[^"]+"',f' IntegrationStepSize="{us/1e6:.17g}"'.encode(),xml)
        assert c==1
    if meta.exists():
        v=jread(meta)
        assert v['source_sha']==dig(xml)and v['load_sha']==sha(dst/'loads.npz')
        return v
    (dst/'configuration.xml.gz').write_bytes(gzip.compress(xml,mtime=0))
    t=time.perf_counter()
    binary=ROOT/job['binary'];assert sha(binary)==job['exe_sha']
    with tempfile.TemporaryDirectory(dir=base.W,prefix='step24b_')as tmp:
        w=Path(tmp);(w/'src.xml').write_bytes(xml)
        (w/'trace.flag').write_text(str(int(5000//us)))
        (w/'axes.flag').touch()
        env=dict(os.environ,APEX_CONE_EPS='1e-11',APEX_BOX_FULL='1')
        env.pop('APEX_BOX_PASSIVE',None)
        pr=subprocess.run([binary,'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=w,
                        env=env,capture_output=True,timeout=1950)
        log=pr.stdout+pr.stderr
        (dst/'solver.log').write_bytes(log)
        assert pr.returncode==0,(stem,log[-400:])
        summary={k:float(v)for k,v in base.readtab(w/'summary.csv')[0].items()}
        n=int(summary['steps'])
        raw=np.fromfile(w/'axes.f64','<f8').reshape(-1,6,19)
        assert len(raw)==n
        h=hashlib.sha256(memoryview(raw)).hexdigest()
        identical='new_step'
        if us==100:
            assert h==jread(LIVE/'runs'/job['trial']/'meta.json')['full_axes_sha']
            identical='bit_exact'
        X,error,relative=local24(raw[:10000000//us],ET.fromstring(xml))
        del raw
        # Four principal wrenches on all 4 shafts, all integration steps.
        np.savez_compressed(dst/'loads.npz',wrench=X[:,:,:4])
        for name in ['box.csv','disk.csv','events.bin','systems.bin','bins.csv']:
            if (w/name).exists():
                if name.endswith('.bin'):(dst/(name+'.gz')).write_bytes(gzip.compress((w/name).read_bytes(),mtime=0))
                else:(dst/name).write_bytes((w/name).read_bytes())
        box=job['law']=='box'
        repairs=len(base.readtab(w/'box.csv')) if box else 0
        converged=all(float(r['repaired'])<=1.e-12 and float(r['after_free'])<=1.e-7 for r in base.readtab(w/'box.csv'))if box else int(base.readtab(w/'disk.csv')[0]['nonconv'])==0
        valid=(summary['time_s']>=10-us*2e-8 and not summary['invalid']and b'Failed'not in log)
        match=valid and summary['min_z']>=2. and summary['max_sin_pitch']<.38 and summary['min_vx']>0 and summary['max_abs_y']<=1.05 and abs(summary['mean_mps']/5.56-1.)<=.03 and converged
        route=sum(len(p.read_text().splitlines())for p in w.glob('*_invalid.txt'))
        v=dict(trial=stem,case='P32',body=job['body'],law=job['law'],us=us,source_sha=dig(xml),exe_sha=job['exe_sha'],
            load_sha=sha(dst/'loads.npz'),axes_sha=h,verification=identical,**summary,error=error,converged=converged,route=route,
            complete=valid,comparable=bool(match and not route),repairs=repairs,matrix=box,elapsed=time.perf_counter()-t)
    djson(meta,v)
    return v
def run():
    jobs=[job for job in jread(LIVE/'lock.json')['jobs']if job['arm']=='N'and job['case']=='P32']
    assert len(jobs)==4
    t=time.perf_counter()
    args=list(itertools.product(jobs,[100,50,25]))
    records=[]
    with Meter('24b_refine',.36)as m,ThreadPoolExecutor(12)as pool:
        m.stage='P32'
        pending=[pool.submit(integrate24b,*a)for a in args]
        for a in as_completed(pending):
            q=a.result();records.append(q)
            print(q['trial'],q['verification'],q['time_s'],q['converged'],round(time.perf_counter()-t,1),flush=True)
    csvout('24b_runs.csv',sorted(records,key=lambda r:r['trial']))
if __name__=='__main__':run()
