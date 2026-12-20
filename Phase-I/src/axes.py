"""Frame audit for the joint stress transformation. Does not modify any source or reference result.
Construct an axial unit vector per shaft and test whether a co-rotating change of basis returns it.
"""
from transfer import *
from ode import BLABEL
from concurrent.futures import ThreadPoolExecutor
OUTDIR=RES/'axes'
def replay(k):
    folder=W/f'axes{k}'
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'trace.flag').write_text('50')
    (folder/'axes.flag').write_text('1')
    # identical actuator and contact parameters; only the early-stop ceiling is diagnostic.
    raw=raw_gait(k).read_text('utf8')
    import re
    raw=re.sub(r' StressLimit="[^"]+"',' StressLimit="1.0e10"',raw)
    (folder/'src.xml').write_text(raw,'utf8')
    start=time.perf_counter()
    p=subprocess.run([ROOT/'third_party/axes.exe','-c','src.xml','--runTimeLimit','2'],cwd=folder,timeout=120,check=True,capture_output=True)
    print('replay',k,p.stderr.decode(errors='ignore')[:170],time.perf_counter()-start,flush=True)
    (OUTDIR/f'{k}.log').write_bytes(p.stdout+p.stderr)
    for n in ['summary.csv','layout.txt']:(OUTDIR/f'{k}_{n}').write_bytes((folder/n).read_bytes())
    return folder
def extract(k):
    folder=W/f'axes{k}'
    rec=np.fromfile(folder/'axes.f64',dtype='<f8').reshape(-1,6,19)
    xp=ET.parse(raw_gait(k)); old=np.load(RES/'gait'/f'{k}.npz')
    trace=np.fromfile(folder/'motion.f64',dtype='<f8').reshape(-1,292)
    indices=[r.split()[1] for r in (folder/'layout.txt').read_text().splitlines() if r.startswith('shaft')]
    assert indices==[b+'Joint' for b in BLABEL]
    scores=np.array([float(readtab(folder/'summary.csv')[0]['peak'+str(j)]) for j in range(6)])
    ar={};pos=np.array([0.,0.,1.]);reports=[]
    pitch_angles=[]
    for i,n in enumerate(indices):
        j=xp.find("JOINT[@ID='"+n+"']")
        raw=rec[:,i]
        R=Rotation.from_quat(raw[:,:4],scalar_first=True).as_matrix()
        S=matq(j.get('StressOrientation'))
        f=raw[:,4:7];tau=raw[:,7:10]-np.cross(raw[:,10:13],f)
        global_axis=R@S[:,2]
        # Original forward rotation and coordinate components from dot products.
        forward=lambda v:np.einsum('nij,nj->ni',R,v)@S.T
        inverse=lambda v:np.einsum('nji,nj->ni',R,v)@S
        v0=np.c_[forward(f),forward(tau)]
        v1=np.c_[inverse(f),inverse(tau)]
        oo=old[n];length=len(oo)
        same=abs(v0[:length]-oo[:,10:16]).max()
        inv=abs(v1-raw[:,13:19]).max()
        direction_error=np.linalg.norm(forward(global_axis)-pos[None],axis=1)
        new_error=np.linalg.norm(inverse(global_axis)-pos[None],axis=1)
        # Third comparison: the bind-pose z direction reconstructed only from anatomical landmarks.
        level=next(z for z in range(3) if ('Thigh','Shank','Tarsus')[z] in n)
        side=n.split('Mid')[0]
        joint_names=['Hip','Knee','Ankle','MTP']
        p1,p2=[np.asarray(ref['pivots'][side+key+'Joint']) for key in joint_names[level:level+2]]
        align=np.dot(S[:,2],(p2-p1)/np.linalg.norm(p2-p1))
        sec=REFS[n]
        pk=[]
        for style,V in zip(['published','local'],[v0,v1]):
            sos=butter(2,5.,fs=10000,output='sos')
            loads=sosfilt(sos,V[:,2:5],axis=0)
            sig=independent_section(np.asarray(sec['xy']),sec['pixel_area'],loads)
            level5=abs(sig).max(1)*1e-6
            pk.append(float(level5.max()))
            ar[style+'_'+n]=loads
        residual=abs(pk[1]-scores[i])
        reports.append(dict(code=k,name=n,n=len(rec),axis_dot=align,forward_force_torque_max_error=same,local_force_torque_max_error=inv,
             forward_unit_RMS=float(np.sqrt(np.mean(direction_error**2))),inverse_unit_max=new_error.max(),orig_peak_MPa=pk[0],local_peak_MPa=pk[1],local_peak_error_MPa=residual))
        print(n,k,'matched',same,inv,'unit',round(reports[-1]['forward_unit_RMS'],4),new_error.max(),'peak',pk,'error',residual,flush=True)
    ar['trace']=trace
    np.savez_compressed(OUTDIR/f'{k}_loads.npz',**ar)
    # Retain the raw, unfiltered wrench + quaternion for independent checking.
    np.savez_compressed(OUTDIR/f'{k}_wrenches.npz',raw=rec[:,:,:13],names=indices)
    return reports
def main():
    OUTDIR.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        if '--reuse' not in sys.argv:list(pool.map(replay,['4','5']))
        rows=sum(list(pool.map(extract,['4','5'])),[])
    table(OUTDIR/'check.csv',rows)
    assert max(r['forward_force_torque_max_error'] for r in rows)<.0001
    assert max(r['local_peak_error_MPa'] for r in rows)<.00001
    assert min(r['axis_dot'] for r in rows)>.99999
    checkpoint('axis',checks=len(rows),steps=sum(r['n'] for r in rows)//6)
if __name__=='__main__':main()