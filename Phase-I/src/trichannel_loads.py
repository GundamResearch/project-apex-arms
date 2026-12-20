"""Capture actual late loading and foot clearance points. No new integration settings."""
from common import *
from scipy.signal import butter,sosfilt
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from xml.etree import ElementTree as ET
import tempfile,gzip,subprocess
from monitor import Meter
import path_audit as pa
import feedback as fb
import robust as rb
TC=RES/'trichannel'
TC.mkdir(exist_ok=True)
def get_loads(key,control,law):
    tag=key+'-H0_P00_'+law+'_local'
    base=RES/'medulla/mid'
    origin=base/'ode'/tag;record=origin if control=='S4' else base/'G19'/tag
    src=gzip.decompress((origin/'configuration.xml.gz').read_bytes())
    old=readj(record/'meta.json')
    xml=ET.fromstring(src)
    if control=='S4':
        act=ROOT/'third_party'/('route_local.exe' if law=='box' else 'cone_local.exe')
        old=old['summary']
    else:act=fb.EXE[law,'local']
    with tempfile.TemporaryDirectory(dir=W) as tmp:
        p=Path(tmp);(p/'src.xml').write_bytes(src);(p/'axes.flag').touch();(p/'trace.flag').write_text('50')
        if control=='G19':
            ctrl=np.r_[fb.BASE_T,4.,.04,.05,.024,.10,fb.WT,fb.BINS.ravel()].astype('<f8').tobytes()
            (p/'feedback.f64').write_bytes(ctrl)
        pr=subprocess.run([act,'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=p,capture_output=True,
          env=dict(os.environ,APEX_CONE_EPS='1e-11'),check=True,timeout=240)
        z=np.fromfile(p/'motion.f64','<f8').reshape(-1,292)
        ref=np.load(record/'trace.npz')
        assert np.array_equal(z[:,1:274].reshape(-1,21,13),ref['states'])
        raw=np.fromfile(p/'axes.f64','<f8').reshape(-1,6,19)
        names=[k.split()[1] for k in (p/'layout.txt').read_text().splitlines() if k.startswith('shaft ')]
        u=readtab(p/'summary.csv')[0]
        assert int(u['steps'])==int(old['steps'])==len(raw)==100001
    checks=[];wrenches=[]
    for j,name in enumerate([pa.bones[2],pa.bones[5]]):
        k=names.index(name);q=raw[:,k]
        joint=xml.find("JOINT[@ID='"+name+"']")
        S=pa.local(joint.get('StressOrientation'))
        refs=pa.board(joint)
        m,d,c=refs
        Y,X=np.where(m);pts=(np.c_[X,Y]+.5-c)*d
        K=np.c_[np.ones(len(X)),pts[:,1],-pts[:,0]]
        Bmat=np.linalg.solve(K.T@K*d.prod(),K[ConvexHull(pts).vertices].T)
        R=Rotation.from_quat(q[:,:4],scalar_first=True).as_matrix()
        f=q[:,4:7];tau=q[:,7:10]-np.cross(q[:,10:13],f)
        for mode in ['published','local']:
            A=S@R if mode=='published' else (R@S).transpose(0,2,1)
            v=np.c_[np.einsum('qij,qj->qi',A,f)[:,2],np.einsum('qij,qj->qi',A,tau)[:,:2]]
            L=sosfilt(butter(2,5.,fs=1.e4,output='sos'),v,axis=0)
            peak=np.max(abs(L@Bmat))*1.e-6
            baseline=readj(record.with_name(tag.replace('local',mode))/'meta.json')
            if control=='S4':baseline=baseline['summary']
            diff=abs(peak-baseline['peak'+str(k)])
            assert diff<1.e-6,(peak,baseline['peak'+str(k)],tag)
            checks.append(dict(trial=key,control=control,contact=law,axis=mode,shaft=name,steps=len(L),peak=peak,error=diff))
            wrenches.append(L*[1.,-1. if j else 1.,1.])
    _,_,_,data=pa.audit(key+'-'+law,(origin,record),48,False,True)
    return checks,np.array(wrenches),data
def points(raw):
    data=raw[(raw[:,2]%3==2)&(raw[:,10]>0)].copy()
    data[data[:,2]>=3,4]*=-1
    return data[:,3:5]
def main():
    fb.set_reference()
    saved=[];clouds=[np.load(rb.RB/'clouds.npz')['nominal2']]
    allpoints=[points(np.load(pa.OUT/'Stan_crossings.npz')['data'].astype('f8'))]
    t=time.perf_counter()
    with Meter('tc_capture',.33) as mon:
        mon.stage='loads'
        for key,mode in [('MD3','G19'),('MD5','S4')]:
            for contact in ('box','disk'):
                c,L,paths=get_loads(key,mode,contact)
                np.savez_compressed(TC/(key+'_'+contact+'.npz'),loads=L,points=points(paths))
                allpoints.append(points(paths));saved+=c
                for x in L:clouds.append(x[ConvexHull(x).vertices])
                print(key,contact,len(paths),max(r['error'] for r in c),flush=True)
    table(TC/'checks.csv',saved)
    x=np.vstack(clouds);s=np.vstack([x,-x])
    hull=s[ConvexHull(s).vertices]
    p=np.vstack(allpoints)
    pos=p[p[:,0]>0];neg=p[p[:,0]<=0]
    positive=pos[ConvexHull(pos).vertices];negative=neg[ConvexHull(neg).vertices]
    assert np.all(positive[:,1]>0) and np.all(negative[:,1]<0)
    np.savez_compressed(TC/'training.npz',loads=hull,P=positive,N=negative,original=clouds[0])
    info=dict(hull=len(hull),positive=len(positive),negative=len(negative),paths=len(p),solves=4,steps=400004,
         maximum_error_MPa=max(v['error'] for v in saved),wall_seconds=time.perf_counter()-t)
    writej(TC/'loads.json',info);checkpoint('trichannel_training',**info);print(info)
if __name__=='__main__':main()
