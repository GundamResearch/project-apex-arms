"""Independent recovery of dynamic section forces for nominal control, TC and follow-ups."""
from common import *
from monitor import Meter
from concurrent.futures import ThreadPoolExecutor,as_completed
from scipy.spatial.transform import Rotation
from scipy.signal import sosfilt,butter
from scipy.spatial import ConvexHull
from xml.etree import ElementTree as ET
import path_audit as pa, feedback as fb, subprocess, gzip,tempfile
from argparse import ArgumentParser
DIR=RES/'margin'
MODES=['published','local']
CONTACT=['box','disk']
TARGETS=[('Stan-H0','S4'),('Stan-H0','G19'),('MD3TC5-H0','S4'),('MD3TC5-H0','G19'),('MD5TC2-C2','S4')]
if (RES/'respace/validation/summary.json').exists():
    for hit in readj(RES/'respace/validation/summary.json')['names']:
        id,case,mode=hit.split('_')
        if case=='P00':TARGETS.append((id,mode))
def registry(key,control,law,proj='local'):
    tag=key+'_P00_'+law+'_'+proj
    if key=='Stan-H0':
        c=RES/'factorial/ode'/tag
        s=c if control=='S4' else RES/'feedback_cross/ode'/tag
    else:
        b=RES/('trichannel/verification' if 'TC' in key else 'respace/validation')
        c=b/'ode'/tag
        s=c if control=='S4' else b/'G19'/tag
    return c,s
def matrix(p,m):
    joint=p.find("JOINT[@ID='"+m+"']")
    return pa.local(joint.get('StressOrientation')),pa.board(joint)
def resolve(raw,S):
    R=Rotation.from_quat(raw[:,:4],scalar_first=True).as_matrix()
    f=raw[:,4:7];tau=raw[:,7:10]-np.cross(raw[:,10:13],f)
    def both(v):
        published=np.einsum('ijk,ik->ij',R,v)@S.T
        local=np.einsum('ikj,ik->ij',R,v)@S
        return np.stack([published,local],axis=1)
    return np.ascontiguousarray(np.concatenate([both(f)[:,:,2:],both(tau)],axis=-1))
def stencil(board):
    mask,pitch,c=board
    y,x=np.where(mask);pts=(np.c_[x,y]+.5-c)*pitch
    G=np.c_[np.ones(len(x)),pts[:,1],-pts[:,0]]
    B=np.linalg.solve((G.T@G)*pitch.prod(),G[ConvexHull(pts).vertices].T)
    return B
def capture(item):
    k,ctrl,g=item
    label='_'.join(item)
    dest=DIR/(label+'.npz');meta=dest.with_suffix('.json')
    src,data=registry(k,ctrl,g);ref=readj(data/'meta.json');ref=ref.get('summary',ref)
    assert ref['completed']
    exe=(fb.EXE[g,'local'] if ctrl=='G19' else ROOT/'third_party'/('route_local.exe' if g=='box' else 'cone_local.exe'))
    inputs=dict(exe=sha(exe),xml=sha(src/'configuration.xml.gz'),motion=sha(data/'trace.npz'),drive=sha(fb.DATA) if ctrl=='G19' else '')
    if dest.exists() and meta.exists():
        r=readj(meta)
        if r['inputs']==inputs and sha(dest)==r['loads']:return r
    with tempfile.TemporaryDirectory(dir=W,prefix='axes_') as d:
        p=Path(d);blob=gzip.decompress((src/'configuration.xml.gz').read_bytes())
        (p/'src.xml').write_bytes(blob);(p/'axes.flag').touch();(p/'trace.flag').write_text('50')
        xml=ET.fromstring(blob)
        if ctrl=='G19':
            u=np.r_[fb.BASE_T,4.,.04,.05,.024,.10,fb.WT,fb.BINS.ravel()].astype('<f8')
            (p/'feedback.f64').write_bytes(u.tobytes())
        pr=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=p,capture_output=True,check=True,
             env=dict(os.environ,APEX_CONE_EPS='1e-11'),timeout=420)
        names=[s.split()[1] for s in (p/'layout.txt').read_text().splitlines() if s.startswith('shaft ')]
        states=np.fromfile(p/'motion.f64','<f8').reshape(-1,292)
        with np.load(data/'trace.npz') as z:assert np.array_equal(states[:,1:274].reshape(-1,21,13),z['states'])
        raw=np.fromfile(p/'axes.f64','<f8').reshape(-1,6,19)
        assert len(raw)==int(ref['steps'])==100001
        raw_digest=sha(p/'axes.f64')
        if g=='disk':assert int(readtab(p/'disk.csv')[0]['nonconv'])==0
    checks=[];err=0.
    for name in pa.bones:
        j=names.index(name)
        S,board=matrix(xml,name)
        L=resolve(raw[:,j],S)
        err=max(err,np.max(abs(L[:,1]-raw[:,j,15:19])))
        q=sosfilt(butter(2,5.,fs=10000.,output='sos'),L,axis=0)
        B=stencil(board)
        for mi,m in enumerate(MODES):
            _,rp=registry(k,ctrl,g,m)
            t=readj(rp/'meta.json');t=t.get('summary',t)
            v=t['peak'+str(j)];actual=abs(q[:,mi,:3]@B).max()*1.e-6
            checks.append(dict(key=k,control=ctrl,ground=g,segment=name,mode=m,solver=v,computed=actual,error=abs(actual-v)))
    assert err<1.e-4 and max(t['error'] for t in checks)<1.e-5,(k,g,err,max(t['error'] for t in checks))
    # Store quaternions and the three world vectors. The final six redundant components are reproducible.
    with dest.with_suffix('.partial').open('wb') as h:
        np.savez_compressed(h,raw=raw[:,:,:13].transpose(1,2,0).copy(),names=names,step=1.e-4,columns='qw qx qy qz Fx Fy Fz Tx Ty Tz rx ry rz'.split())
    dest.with_suffix('.partial').replace(dest)
    r=dict(inputs=inputs,label=label,source=src.relative_to(ROOT).as_posix(),trace=data.relative_to(ROOT).as_posix(),raw_sha=raw_digest,
         loads=sha(dest),steps=len(raw),coordinate_error=err,checks=checks)
    writej(meta,r);print(label,len(raw),err,flush=True)
    return r
def streams(k,c,g):
    name='_'.join([k,c,g])
    p=DIR/(name+'.npz')
    with np.load(p) as z:
        a=z['raw'].transpose(2,0,1);labels=z['names'].tolist()
    xml=ET.fromstring(gzip.decompress((registry(k,c,g)[0]/'configuration.xml.gz').read_bytes()))
    for n in pa.bones:
        S,board=matrix(xml,n)
        yield n,board,resolve(a[:,labels.index(n)],S)
def main(args):
    DIR.mkdir(exist_ok=True)
    fb.set_reference()
    tasks=[(a,c,m) for a,c in TARGETS for m in CONTACT]
    t=time.perf_counter()
    with Meter('margin_capture',.5) as mon,ThreadPoolExecutor(args.threads) as pool:
        mon.stage='recapture';out=list(pool.map(capture,tasks))
    v=[r for d in out for r in d['checks']]
    table(DIR/'checks.csv',v)
    s=dict(n=len(tasks),steps=sum(r['steps'] for r in out),verifications=len(v),err=max(r['error'] for r in v),seconds=time.perf_counter()-t)
    writej(DIR/'capture.json',s);checkpoint('margin_capture',**s);print(s)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--threads',type=int,default=4);main(p.parse_args())