"""A15. Paired reference and transfer histories. All retained load rows are binary64."""
from plan12 import *
import io,argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from scipy.signal import sosfilt,butter
from margin_capture import matrix,resolve,stencil
from paired_factor import board,qr_kernel
from monitor import Meter
HOME=RES/'azimuth15';GRAD=RES/'gradient14'
POLICY=ROOT/'docs/Azimuth15.md'
NAMES=readj(RES/'paired_segments/summary.json')['order']
from scipy.spatial import ConvexHull
LEVELS=['S','G','D06','U','D12']
ANGLES=np.deg2rad([-30.,-15.,-5.,0.,5.,15.,30.])
def recapture(key):
    case,body,law=key
    name='N_'+case+'_'+body;label=name+'_'+law
    target=HOME/'runs'/label;target.mkdir(exist_ok=True,parents=True)
    OUT=RES/('coverage14' if body=='U' else 'gradient14')
    src=OUT/'inputs'/name/'configuration.xml.gz'
    exe=EXE/(law+'_local.exe')
    refs=[OUT/'runs'/(label+'_'+m)/'bins.csv.gz' for m in AXES]
    fp=dict(input=sha(src),exe=sha(exe),solver=[sha(x)for x in refs],script=sha(__file__),
      plan=sha(POLICY),transform=sha(ROOT/'src/margin_capture.py'),
      qr=sha(ROOT/'src/paired_factor.py'))
    dest=target/'summary.json'
    if dest.is_file():
        info=readj(dest)
        if info['input']==fp and sha(target/'force.npz')==info['loads']:return info
        raise ValueError('Archived inputs differ for '+label)
    blob=gzip.decompress(src.read_bytes());tree=ET.fromstring(blob)
    with tempfile.TemporaryDirectory(dir=W,prefix='replayAngle_')as temp:
        w=Path(temp);(w/'src.xml').write_bytes(blob);(w/'axes.flag').touch()
        env=dict(os.environ,APEX_CONE_EPS='1e-11',APEX_BOX_FULL='1')
        env.pop('APEX_BOX_PASSIVE',None)
        p=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit','2','--runTimeLimit','2'],cwd=w,env=env,capture_output=True,check=True,timeout=600)
        raw=np.fromfile(w/'axes.f64','<f8').reshape(-1,6,19)
        steps=len(raw);digest=sha(w/'axes.f64')
        assert steps==int(readtab(w/'summary.csv')[0]['steps'])and 20000<=steps<=20001
        raw=raw[:20000,:,:];(target/'solver.log').write_bytes(p.stdout+p.stderr)
        assert [x.split()[1]for x in(w/'layout.txt').read_text().splitlines()if x.startswith('shaft ')]==NAMES
        with gzip.open(refs[1],'rt')as f:assert readtab(w/'bins.csv')==list(csv.DictReader(f))[:8]
    oracle=[]
    for path in refs:
        with gzip.open(path,'rt')as f:oracle.append(list(csv.DictReader(f))[:8])
    sos=butter(2,5.,fs=1.e4,output='sos')
    signals={};diag=err=0.;checks=[];extras=[];qerr=0.
    for j,n in enumerate(NAMES):
        s,w=matrix(tree,n);F=resolve(raw[:,j,:],s)
        err=max(err,float(abs(F[:,1,:]-raw[:,j,15:19]).max()))
        filt=sosfilt(sos,F[:,:,:3],axis=0)
        k0=stencil(w)*1.e-6
        pts,area=board(w)
        k=qr_kernel(pts,area)
        assert abs(k[0]).max()<.001 and abs(k[0]-k[0,0]).max()<1.e-12
        for i,m in enumerate(AXES):
            X=np.ascontiguousarray(filt[:,i,:])
            sig=X@k0
            bybin=abs(sig).reshape(8,-1).max(1)
            diag=max(diag,max(abs(float(t[f's{j}'])-v)for t,v in zip(oracle[i],bybin)))
            if j%3==1:continue
            # Do not assume the QR kernel has the same hull order or collinear points.
            qr=abs(X@k).max();qerr=max(qerr,abs(qr-bybin.max()))
            h=ConvexHull(k[1:].T);radius=np.min(-h.equations[:,-1])
            assert radius>0
            l=np.hypot(X[:,1],X[:,2]);base=abs(X[:,0])
            lower=base*min(k[0])+radius*l
            upper=base*max(k[0])+np.linalg.norm(k[1:],axis=0).max()*l
            name=f's{j}a{i}'
            signals[name]=(X,k,lower,upper)
            # Seven full-record checks of signed rotations by direct matrix products, independent of any pruning.
            for a0 in ANGLES:
                ca=np.cos(a0);sa=np.sin(a0)
                km=k0.copy();km[1]=k0[1]*ca+k0[2]*sa;km[2]=k0[2]*ca-k0[1]*sa
                v=abs(X@km).max()
                checks.append([j,i,float(np.degrees(a0)),v])
    assert diag<1.e-5 and err<1.e-4 and qerr<1.e-7,(label,diag,err,qerr)
    keep={};rkeys=0;potential=0;remaining=0;details={}
    for region in [0,2]:
        members=[k for k in signals if int(k[1])%3==region]
        floor=max(signals[k][2].max()for k in members)
        for name in members:
            X,k,lo,hi=signals[name]
            take=np.flatnonzero(hi>=floor-1.e-7);removed=hi[hi<floor-1.e-7]
            keep[name]=X[take];keep['k'+name]=k;keep['j'+name]=take.astype(np.int32)
            potential+=2*len(X)*k.shape[1]
            remaining+=2*len(take)*k.shape[1]
            rkeys+=len(take)
            details[name]=dict(n=len(take),floor=floor,excluded_max=removed.max(initial=0.),points=k.shape[1])
    np.savez_compressed(target/'force.npz',**keep)
    info=dict(input=fp,trial=label,raw=digest,steps=steps,case=case,body=body,law=law,used=len(raw),axis_error=err,stress_error=diag,qr_error=qerr,
             checks=checks,rows=rkeys,total=potential,remain=remaining,detail=details,loads=sha(target/'force.npz'))
    writej(dest,info);return info
def run(workers,sample=None):
    plan=list(itertools.product([q+'%02d'%u for u in range(1,33)for q in 'PQ'],LEVELS,LAWS))
    if sample:plan=plan[:sample]
    rows=[];t=time.perf_counter()
    with Meter('angle15'if not sample else 'angle_probe',2.)as meter,ThreadPoolExecutor(workers)as pool:
        meter.stage='wrench'
        for f in as_completed([pool.submit(recapture,q)for q in plan]):
            r=f.result();rows.append(r)
            if len(rows)%32==0 or len(rows)<3:
                print(len(rows),r['trial'],r['rows'],r['stress_error'],round(time.perf_counter()-t,1),flush=True)
            if len(rows)%128==0:checkpoint('azimuth_replay',n=len(rows),steps=sum(r['steps']for r in rows))
    if sample:return
    assert len(rows)==640
    rows.sort(key=lambda a:a['trial'])
    stats=dict(n=len(rows),steps=sum(r['steps']for r in rows),seconds=sum(r['steps']for r in rows)/1e4,
      bins=len(rows)*6*2*8,total=sum(r['total']for r in rows),remained=sum(r['remain']for r in rows),
      rows=sum(r['rows']for r in rows),errors={k:max(q[k]for q in rows)for k in ['stress_error','qr_error','axis_error']},
      policy=sha(POLICY),elapsed_s=time.perf_counter()-t)
    writej(HOME/'summary.json',stats);checkpoint('angle15_completed',**stats);print(stats)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--threads',type=int,default=8);a.add_argument('--sample',type=int)
    arg=a.parse_args();run(arg.threads,arg.sample)