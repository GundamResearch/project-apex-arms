"""Read-only instrumentation of the common set. Rebuild every reported peak from the original body wrenches."""
from common import *
import gzip,subprocess,tempfile,shutil,itertools,argparse
from xml.etree import ElementTree as ET
from scipy.spatial import ConvexHull
from scipy.signal import butter,sosfilt
from concurrent.futures import ThreadPoolExecutor,as_completed
from monitor import Meter
from margin_capture import matrix,resolve,stencil
import paired_segments as ps
DIR=RES/'paired_loads'
PROTOCOL=ROOT/'docs/截面与载荷互换.md'
def source(c,b,g):
    return RES/'joint_check/ode'/f'{ps.BODIES[b]}_{c}_{g}_local'/'configuration.xml.gz'
def descriptor(key):
    c,b,g=key
    exe=ROOT/('build/boxfix/local.exe'if g=='box'else'third_party/cone_local.exe')
    p=source(c,b,g)
    refs=[ps.locate(c,'S4',100,b,g,a)[0]/'meta.json'for a in ['published','local']]
    return dict(case=c,body=b,law=g,exe=exe.relative_to(ROOT).as_posix(),binary=sha(exe),
      config=p.relative_to(ROOT).as_posix(),xml=sha(p),parent=[v.relative_to(ROOT).as_posix()for v in refs],digests=[sha(v)for v in refs],
      plan=sha(PROTOCOL),capture=sha(__file__),transform=sha(ROOT/'src/margin_capture.py'))
def capture(key):
    start=time.perf_counter()
    c,b,g=key;label='_'.join(key)
    dst=DIR/'runs'/label;dst.mkdir(exist_ok=True,parents=True)
    meta=dst/'meta.json';npz=dst/'vertices.npz'
    identity=descriptor(key)
    if meta.exists():
        old=readj(meta)
        if old['identity']==identity and npz.exists() and old['loads']==sha(npz):return old
    assert shutil.disk_usage(W).free>5*2**30
    blob=gzip.decompress((ROOT/identity['config']).read_bytes())
    xml=ET.fromstring(blob)
    refs=[readj(ROOT/p)for p in identity['parent']]
    refs=[u.get('summary',u)for u in refs]
    with tempfile.TemporaryDirectory(dir=W,prefix='section_recapture_')as td:
        p=Path(td)
        (p/'src.xml').write_bytes(blob);(p/'axes.flag').write_text('1')
        env=dict(os.environ,APEX_CONE_EPS='1e-11')
        for name in ('APEX_BOX_PASSIVE','APEX_BOX_FULL'):env.pop(name,None)
        proc=subprocess.run([ROOT/identity['exe'],'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=p,
            env=env,capture_output=True,timeout=420,check=True)
        log=proc.stdout+proc.stderr
        assert b'Failed' not in log
        (dst/'solver.log').write_bytes(log)
        summary={k:float(v)for k,v in readtab(p/'summary.csv')[0].items()}
        for v in refs:
            for f in ('steps','time_s','mass_kg','travel_m','mechanical_J','metabolic_J','min_z','max_sin_pitch','max_abs_y'):
                assert summary[f]==v[f],(label,f,summary[f],v[f])
        events=0
        if g=='disk':assert int(readtab(p/'disk.csv')[0]['nonconv'])==0
        else:
            box=readtab(p/'box.csv');events=len(box)
            assert events==log.count(b'LCP internal error')==refs[1].get('repairs',0)
            assert all(float(q['repaired'])<=1e-12 for q in box)
        for name in ['layout.txt','summary.csv','disk.csv'if g=='disk'else 'box.csv']:
            (dst/name).write_bytes((p/name).read_bytes())
        names=[a.split()[1]for a in (p/'layout.txt').read_text().splitlines()if a.startswith('shaft ')]
        assert names==readj(ps.DATA/'summary.json')['order']
        raw=np.fromfile(p/'axes.f64','<f8').reshape(-1,6,19)
        digest=sha(p/'axes.f64')
        assert int(summary['steps'])==len(raw)==100001
    data={};checks=[];err=0.;n=0
    for j,name in enumerate(names):
        axes,board=matrix(xml,name)
        field=resolve(raw[:,j,:],axes)
        err=max(err,float(abs(field[:,1]-raw[:,j,15:19]).max()))
        filtered=sosfilt(butter(2,5.,fs=10000.,output='sos'),field[:,:,:3],axis=0)
        C=stencil(board)
        for i,m in enumerate(['published','local']):
            x=filtered[:,i,:].copy()
            y=ConvexHull(x)
            q=y.vertices
            assert len(q)==len(set(q.tolist()))
            L=x[q]
            n+=len(q)
            data[name+'_'+m]=L
            data[name+'_'+m+'_index']=q.astype('i4')
            extreme=abs(L@C).max()*1.e-6
            scanned=max(abs(x[a:a+4096]@C).max() for a in range(0,len(x),4096))*1.e-6
            old=refs[i]['peak'+str(j)]
            assert abs(extreme-scanned)<1.e-9 and abs(scanned-old)<1.e-5,(label,name,m,old,scanned,extreme)
            checks.append(dict(id=label,section=name,axis=m,original=old,scanned=scanned,vertices=extreme,err=abs(scanned-old),
                          compact_err=abs(extreme-scanned),n=len(q)))
    assert err<1e-4,err
    part=npz.with_suffix('.partial')
    with open(part,'wb')as f:np.savez_compressed(f,**data)
    part.replace(npz)
    rec=dict(identity=identity,id=label,raw_sha256=digest,loads=sha(npz),time_s=summary['time_s'],steps=len(raw),events=events,
             coordinates=err,n_vertices=n,checks=checks,seconds=time.perf_counter()-start)
    writej(meta,rec)
    print(label,rec['steps'],rec['events'],n,max(r['err']for r in checks),flush=True)
    return rec
def run(nt):
    DIR.mkdir(exist_ok=True)
    cases=[r for r in readtab(ps.DATA/'paired.csv')if r['us']=='100']
    assert len(cases)==14 and all(x['control']=='S4'for x in cases)
    jobs=list(itertools.product([r['case']for r in cases],ps.BODIES,ps.LAWS))
    assert len(set(jobs))==len(jobs)==56
    t=time.perf_counter()
    with Meter('paired_loads',1.)as mon,ThreadPoolExecutor(nt)as pool:
        mon.stage='read_only_capture'
        results=list(pool.map(capture,jobs))
    ck=[v for q in results for v in q['checks']]
    table(DIR/'checks.csv',ck)
    stat=dict(jobs=len(jobs),steps=sum(q['steps']for q in results),events=sum(q['events']for q in results),vertices=sum(q['n_vertices']for q in results),
        solves=[q['id']for q in results],coordinates=max(q['coordinates']for q in results),check=len(ck),
        error=max(r['err']for r in ck),compressed_error=max(r['compact_err']for r in ck),elapsed_s=time.perf_counter()-t)
    writej(DIR/'summary.json',stat);checkpoint('paired_loads',**stat);print(stat)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=14)
    run(p.parse_args().threads)
