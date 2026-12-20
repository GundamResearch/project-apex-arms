"""Independent time-domain and beam reconstruction from body loads, first two seconds of F12 P01."""
from plan12 import *
from scipy.signal import butter,sosfilt
from margin_capture import matrix,resolve,stencil
from monitor import Meter
from concurrent.futures import ThreadPoolExecutor
import argparse,io
DEST=OUT/'wrench'
def one(key):
    label,law=key
    dst=DEST/(label+'_'+law);dst.mkdir(parents=True,exist_ok=True)
    source=OUT/'inputs'/label/'configuration.xml.gz'
    exe=EXE/(law+'_local.exe')
    folder=OUT/'runs'/(label+'_'+law+'_local')
    refs=[OUT/'runs'/(label+'_'+law+'_'+m)for m in AXES]
    parents=[readj(p/'meta.json')for p in refs]
    blob=gzip.decompress(source.read_bytes());root=ET.fromstring(blob)
    u=parents[0]['us'];ns=250000//u;fs=1.e6/u
    stamp=dict(xml=sha(source),binary=sha(exe),hashes=[sha(p/'bins.csv.gz')for p in refs],
               script=sha(__file__),transform=sha(ROOT/'src/margin_capture.py'))
    path=dst/'meta.json'
    if path.is_file() and readj(path)['id']==stamp:return readj(path)
    with tempfile.TemporaryDirectory(dir=W,prefix='recap12_')as d:
        w=Path(d);(w/'src.xml').write_bytes(blob);(w/'axes.flag').touch()
        env=dict(os.environ,APEX_BOX_FULL='1',APEX_CONE_EPS='1e-11');env.pop('APEX_BOX_PASSIVE',None)
        p=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit','2','--runTimeLimit','2'],cwd=w,capture_output=True,env=env,timeout=600,check=True)
        (dst/'solver.log').write_bytes(p.stdout+p.stderr)
        names=[x.split()[1] for x in (w/'layout.txt').read_text().splitlines() if x.startswith('shaft ')]
        assert names==readj(RES/'paired_segments/summary.json')['order']
        raw=np.fromfile(w/'axes.f64','<f8').reshape(-1,6,19)
        assert len(raw)==int(readtab(w/'summary.csv')[0]['steps'])
        digest=sha(w/'axes.f64')
        recorded=readtab(w/'bins.csv')
        assert 0<len(recorded)<=8
        assert recorded==list(csv.DictReader(io.StringIO(gzip.decompress((folder/'bins.csv.gz').read_bytes()).decode())))[:len(recorded)]
    series=[];maxerr=0.;samples={};wrenches={};stride=5000//u
    for j,name in enumerate(names):
        S,B=matrix(root,name)
        F=resolve(raw[:,j,:],S)
        maxerr=max(maxerr,float(abs(F[:,1,:]-raw[:,j,15:19]).max()))
        filtered=sosfilt(butter(2,5.,fs=fs,output='sos'),F[:,:,:3],axis=0)
        C=stencil(B)
        for i,m in enumerate(AXES):
            ref=list(csv.DictReader(io.StringIO(gzip.decompress((refs[i]/'bins.csv.gz').read_bytes()).decode())))
            sig=abs(filtered[:,i,:]@C).max(axis=1)*1.e-6
            samples[f'{j}_{m}']=sig[::stride]
            wrenches[f'{j}_{m}']=filtered[::stride,i,:]
            for h,b in enumerate(ref[:len(recorded)]):
                estimate=sig[ns*h:ns*(h+1)].max()
                oracle=float(b[f's{j}'])
                series.append(dict(label=label,law=law,axis=m,section=name,bin=h+1,original=oracle,recomputed=estimate,error=abs(oracle-estimate)))
    nmax=max(q['error']for q in series)
    assert nmax<1.e-5 and maxerr<1e-4,(key,nmax,maxerr)
    np.savez_compressed(dst/'filtered.npz',t=(np.arange(0,len(raw),stride)+1)*u/1e6,**samples)
    np.savez_compressed(dst/'loads.npz',t=(np.arange(0,len(raw),stride)+1)*u/1e6,**wrenches)
    table(dst/'check.csv',series)
    obj=dict(id=stamp,label=label,law=law,steps=len(raw),us=u,raw_sha=digest,n=len(series),maxerr=nmax,wrench_error=maxerr)
    writej(path,obj);print(label,law,len(raw),nmax,flush=True)
    return obj
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--arms',default='NMHK');a.add_argument('--threads',type=int,default=3)
    op=a.parse_args();jobs=[(arm+'_P01_'+b,g)for arm in op.arms for b in ('SGAR'if arm=='N'else'SR')for g in LAWS]
    t=time.perf_counter()
    with Meter('wrench12_'+op.arms,1)as meter,ThreadPoolExecutor(op.threads)as pool:
        meter.stage='wrenches';rows=list(pool.map(one,jobs))
    data=dict(n=len(rows),steps=sum(q['steps']for q in rows),seconds=sum(q['steps']*q['us']*1.e-6 for q in rows),
       compared=sum(q['n']for q in rows),max_error=max(q['maxerr']for q in rows),wrench_error=max(q['wrench_error']for q in rows))
    writej(DEST/(op.arms+'.json'),data);checkpoint('wrench12_'+op.arms,**data);print(data,'elapsed',time.perf_counter()-t)
