"""Training loads. Reference body only. First two cycles. Held paths differ in contact law."""
from rings import *
from ode import tempfile,gzip
RB=RES/'robust'
def train_disk():
    RB.mkdir(exist_ok=True)
    base=RES/'challenges/ode/Stan_nominal_local'
    goal=RES/'disk_contact/reports/Stan_nominal_1e-11_local'
    data=gzip.decompress((base/'configuration.xml.gz').read_bytes())
    assert hashlib.sha256(data).hexdigest()==readj(goal/'meta.json')['source_hash']
    with tempfile.TemporaryDirectory(prefix='robust_',dir=W) as temp:
        t0=time.perf_counter()
        p=Path(temp);(p/'src.xml').write_bytes(data);(p/'axes.flag').write_text('1');(p/'trace.flag').write_text('50')
        t=2*readj(base/'meta.json')['summary']['period']
        cp=subprocess.run([ROOT/'third_party/cone_local.exe','-c','src.xml','--simulationTimeLimit',str(t),'--runTimeLimit','2'],cwd=p,
            env=dict(os.environ,APEX_CONE_EPS='1e-11'),check=True,capture_output=True)
        rec=np.fromfile(p/'axes.f64',dtype='<f8').reshape(-1,6,19)
        assert len(rec)==TRAIN_N
        z=np.fromfile(p/'motion.f64',dtype='<f8').reshape(-1,292)
        ref=np.load(goal/'trace.npz')
        assert np.array_equal(z[:,1:274].reshape(-1,21,13),ref['states'][:len(z)])
        names=[k.split()[1] for k in (p/'layout.txt').read_text().splitlines() if k.startswith('shaft ')]
        np.savez_compressed(RB/'disk_train.npz',raw=rec[:,:,:13],names=names)
        print('disk train exact',t,rec.shape,flush=True)
        checkpoint('robust_disk_capture',steps=len(rec),seconds=time.perf_counter()-t0)
def gather():
    keys={}
    for kind,path in [('box',RES/'axes/4_wrenches.npz'),('disk',RB/'disk_train.npz')]:
        z=np.load(path);raw=z['raw'][:TRAIN_N];sh=list(z['names'])
        for n in BONES:
            q=raw[:,sh.index(n)]
            v=q[:,4:7]
            tau=q[:,7:10]-np.cross(q[:,10:13],v)
            Rm=Rotation.from_quat(q[:,:4],scalar_first=True).as_matrix();S=matq(GS.find("JOINT[@ID='"+n+"']").get('StressOrientation'))
            for m in MODES:
                rot=S@Rm if m=='published' else (Rm@S).transpose(0,2,1)
                u=np.c_[np.einsum('qij,qj->qi',rot,v)[:,2],np.einsum('qij,qj->qi',rot,tau)[:,:2]]
                for hz in [5,6]:
                    L=sosfilt(butter(2,hz,fs=10000,output='sos'),u,axis=0)
                    if kind=='box' and hz==5:
                        assert abs(L-loadset(m)[BONES.index(n)]).max()<1.e-5
                    keys[(kind,n,m,hz)]=L
    return keys
def extract(loads,group,task):
    case=[]
    for (kind,name,mode,hz),L in loads.items():
        j=BONES.index(name)
        if j%3!=group:continue
        if task=='nominal' and hz!=5:continue
        # The left reference bitmap is mirrored in Y. Express left moments in the right geometry.
        # Mx multiplies y, My multiplies -x.
        signs=np.array([1,-1 if j>=3 else 1,1])
        q=L[ConvexHull(L).vertices]
        for angle in ([0.] if task=='nominal' else [-10.,-5.,0.,5.,10.]):
            a=np.deg2rad(angle)
            R=np.array([[1,0,0],[0,np.cos(a),np.sin(a)],[0,-np.sin(a),np.cos(a)]])
            case.append((q@R)*signs)
    v=np.vstack(case);z=np.vstack([v,-v])
    hull=z[ConvexHull(z).vertices]
    return np.ascontiguousarray(hull)
if __name__=='__main__':
    train_disk();L=gather();info={}
    for k in range(3):
        for task in ['nominal','robust']:
            a=extract(L,k,task);print(k,task,len(a));info[task+str(k)]=a
    np.savez_compressed(RB/'clouds.npz',**info)
