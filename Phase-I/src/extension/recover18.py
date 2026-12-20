"""R18. Recover only previously unrecorded local force components. No original input or result is overwritten."""
from plan12 import *
from monitor import Meter
from margin_capture import resolve,matrix
from concurrent.futures import ThreadPoolExecutor,as_completed
from itertools import product
D=RES/'smooth17'; H=RES/'scale18'
def lock():
    H.mkdir(exist_ok=True)
    spec=ROOT/'docs/Scale18.md'
    file=H/'plan.json'
    x=[q['case']for q in readj(D/'protocol.json')['cases'] if q['position']!=1]
    assert len(set(x))==48
    items=list(product(x,'SLB',['box','disk']))
    assert all(not (D/'runs'/f'N_{c}_{b}_{g}_local'/'loads.npz').exists()for c,b,g in items)
    rec=dict(spec=sha(spec),parent=sha(D/'protocol.json'),fields=sha(D/'equivalent.csv'),earlier=sha(ROOT/'publication/data/Q17_fields.csv'),
             thresholds=[36,24,43],replays=len(items),cases=x)
    if file.is_file():assert readj(file)==rec
    else:
        writej(file,rec);checkpoint('R18_lock',sha=sha(spec),plan=sha(file),replays=len(items))
    return items
def grab(job):
    c,b,g=job; trial=f'N_{c}_{b}_{g}_local';base=D/'runs'/trial;dest=H/'runs'/trial
    dest.mkdir(exist_ok=True,parents=True)
    ref=base/'meta.json'; z=readj(ref)
    assert z['trial']==trial and z['us']==100 and z['steps']>=20000 and sha(ROOT/z['binary'])==z['exe_sha']
    src=ROOT/z['src']/'configuration.xml.gz'
    xml=gzip.decompress(src.read_bytes());assert hashlib.sha256(xml).hexdigest()==z['source_sha']
    record=dest/'summary.json';astore=dest/'loads.npz'
    if record.is_file():
        rec=readj(record)
        assert rec['source']==sha(ref) and rec['loads']==sha(astore) and rec['script']==sha(__file__)
        return rec
    with tempfile.TemporaryDirectory(prefix='r18_',dir=W)as td:
        w=Path(td);(w/'src.xml').write_bytes(xml);(w/'axes.flag').touch();(w/'trace.flag').write_text('50')
        env=dict(os.environ,APEX_CONE_EPS='1e-11',APEX_BOX_FULL='1');env.pop('APEX_BOX_PASSIVE',None)
        p=subprocess.run([ROOT/z['binary'],'-c','src.xml','--simulationTimeLimit','2','--runTimeLimit','2'],cwd=w,capture_output=True,env=env,timeout=650)
        log=p.stdout+p.stderr;(dest/'solver.log').write_bytes(log);assert p.returncode==0,log[-500:]
        report=readtab(w/'summary.csv')[0];steps=int(float(report['steps']))
        assert steps in (20000,20001) and (w/'axes.f64').stat().st_size==steps*6*19*8
        before=gzip.decompress((base/'bins.csv.gz').read_bytes()).splitlines()[:9]
        now=(w/'bins.csv').read_bytes().splitlines()[:9]
        assert len(before)==len(now)==9 and now==before,(trial,before[1][:120],now[1][:120])
        raw=np.fromfile(w/'axes.f64',dtype='<f8',count=20000*6*19).reshape(20000,6,19)
        order=readj(RES/'paired_segments/summary.json')['order']
        assert [s.split()[1] for s in(w/'layout.txt').read_text().splitlines()if s.startswith('shaft ')]==order
        err=0.
        for j in [0,2,3,5]:
            v,_=matrix(ET.fromstring(xml),order[j])
            err=max(err,float(abs(raw[:,j,15:19]-resolve(raw[:,j,:],v)[:,1,:]).max()))
        assert err<1.e-4
        np.savez_compressed(astore,wrench=raw[:,[0,2,3,5],15:19],order=np.array(order)[[0,2,3,5]])
        rec=dict(trial=trial,case=c,body=b,law=g,steps=steps,seconds=steps*1.e-4,bins=8,match=hashlib.sha256(b'\n'.join(now)).hexdigest(),
                 loads=sha(astore),error=err,source=sha(ref),script=sha(__file__),raw=hashlib.sha256(raw.tobytes()).hexdigest(),config=z['source_sha'])
        writej(record,rec)
        return rec
def main(threads):
    items=lock();t0=time.perf_counter()
    rows=[]
    with Meter('scale18_replay',1.)as m,ThreadPoolExecutor(threads)as pool:
        m.stage='recapture'
        for task in as_completed(pool.submit(grab,r)for r in items):
            rows.append(task.result())
            if len(rows)%24==0:print('matched',len(rows),round(time.perf_counter()-t0,2),flush=True)
    rows.sort(key=lambda r:r['trial']);table(H/'calls.csv',rows)
    data=dict(calls=len(rows),steps=sum(q['steps']for q in rows),max_error=max(q['error']for q in rows),elapsed=time.perf_counter()-t0,threads=threads,sha=sha(H/'calls.csv'))
    writej(H/'replayed.json',data);checkpoint('R18_replay',**data);print(data)
if __name__=='__main__':main(int(sys.argv[1]))
