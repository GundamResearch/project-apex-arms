"""Validate analytic paths at recorded 200-Hz body poses, no new dynamics steps.
Collision test in physical (local) planes, independent of the stress-projection choice.
"""
from common import *
import tempfile,gzip,subprocess
from xml.etree import ElementTree as ET
from scipy.spatial.transform import Rotation
from scipy.ndimage import binary_fill_holes,label
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from functools import lru_cache
OUT=RES/'path_audit'
P=ROOT/'third_party/path_probe.exe'
bones=['RightMidThighJoint','RightMidShankJoint','RightMidTarsusJoint','LeftMidThighJoint','LeftMidShankJoint','LeftMidTarsusJoint']
def vec(s):return np.array(s.split()[1:],float)
def local(s):return Rotation.from_quat(vec(s),scalar_first=True).as_matrix()
def planes(joints,src):
    ids=list(src['bodies']);states=src['states']
    output=[]
    for joint in joints:
        name=joint.get('StressOrigin').split()[0]
        assert name==joint.get('Body1ID')==joint.get('StressOrientation').split()[0]
        q=states[:,ids.index(name)]
        Q=Rotation.from_quat(q[:,3:7],scalar_first=True).as_matrix()
        c=q[:,:3]+Q@vec(joint.get('StressOrigin'))
        R=Q@local(joint.get('StressOrientation'))
        assert abs(np.linalg.det(R)-1.).max()<1e-10
        output.append(np.c_[c,R.transpose(0,2,1).reshape(-1,9)])
    return np.stack(output,axis=1)
def disk_folder(kind,mode):
    return RES/'disk_contact/reports'/f'{kind}_nominal_1e-11_{mode}'
def catalog():
    sources={}
    for key in ['Stan','F20','A20','C1','C2','C3']:
        src=RES/('concepts' if key.startswith('C') else 'challenges')/'ode'/(key+'_nominal_local')
        sources[key]=(src,src)
    for key in ['Stan','F20','A20','NR30']:
        for fr in ('box','disk'):
            src=RES/'mu_followup/ode'/(key+'_mu0850_'+fr+'_local')
            sources[key+'_'+fr+'085']=(src,src)
    for key in ['Stan-H0','NR30-H0','NR30-C2']:
        for case in ('P00','Q00'):
            for fr in ('box','disk'):
                name='_'.join([key,case,fr,'local'])
                src=RES/'factorial/ode'/name
                z=RES/'feedback_cross/ode'/name
                sources[key+'_'+case+'_'+fr+'_G19']=(src,z)
    return sources
def capture(path,arc,save_lines=False):
    src,zpath=path
    xml=gzip.decompress((src/'configuration.xml.gz').read_bytes())
    x=ET.fromstring(xml)
    js=[x.find("JOINT[@ID='"+k+"']") for k in bones]
    z=dict(np.load(zpath/'trace.npz'))
    q=planes(js,z)
    T=len(q)
    assert list(z['bodies'])==sorted(z['bodies'])
    with tempfile.TemporaryDirectory(dir=W,prefix='pose_') as td:
        f=Path(td)
        (f/'src.xml').write_bytes(xml)
        np.concatenate([z['states'][:,:,:7].reshape(T,-1),q.reshape(T,-1)],axis=1).astype('<f8').tofile(f/'samples.f64')
        if save_lines:(f/'polylines.flag').touch()
        pr=subprocess.run([P,'-c','src.xml','--runTimeLimit','2'],cwd=f,capture_output=True,env=dict(os.environ,APEX_ARC=str(arc)),timeout=120)
        if pr.returncode or not (f/'lengths.f64').exists():raise RuntimeError((pr.returncode,pr.stdout[-280:],pr.stderr[-350:]))
        layout=(f/'probe.txt').read_text().splitlines()
        assert [v.split()[1] for v in layout if v.startswith('body ')]==list(z['bodies'])
        ids=[v.split()[1] for v in layout if v.startswith('path ')]
        assert len(ids)==78
        hit=np.fromfile(f/'intersections.f64','<f8').reshape(-1,8)
        audit=np.fromfile(f/'lengths.f64','<f8').reshape(T,78,6)
        poly=None
        if save_lines:poly=np.fromfile(f/'polylines.f32','<f4').reshape(-1,78,18,3)
    assert np.all(np.isfinite(hit)) and np.all(np.isfinite(audit))
    assert abs(hit[:,7]).max()<5.e-12
    return js,z,ids,hit,audit,poly
def pilot():
    for name in ['Stan','NR30_disk085']:
        js,z,ids,hit,q,poly=capture(catalog()[name],48,True)
        print(name,'crossings',hit.shape,'states',q.shape,'display',poly.shape,'residual',abs(hit[:,7]).max())
        for ix in np.unique(q[:,:,4]):
            d=q[q[:,:,4]==ix];rel=d[:,1]/d[:,0]-1
            print('wrap',ix,len(d),np.percentile(rel,[0,50,99,100]),np.max(abs(d[:,2:4])))
        print('nearby',sum((hit[:,3:5]**2).sum(1)<.15**2),'length min',q[:,:,0].min())


def board(j):
    nx,ny=map(int,j.get('StressBitmapDimensions').split())
    dx,dy=map(float,j.get('StressBitmapPixelSize').split())
    q=np.array([s=='1' for s in j.get('StressBitmap') if s in '01']).reshape(ny,nx)[::-1].copy()
    y,x=np.where(q)
    ctr=np.array([x.mean()+.5,y.mean()+.5])
    return q,np.array([dx,dy]),ctr
def raster(q,p,step,ctr):
    x,y=np.floor(p/step+ctr).astype('i4').T
    ok=(x>=0)&(x<q.shape[1])&(y>=0)&(y<q.shape[0])
    val=np.zeros(len(p),bool)
    val[ok]=q[y[ok],x[ok]]
    return val
def edges(q,step,ctr):
    padded=np.pad(q,1)
    start=[];extent=[]
    for k in [0,1]:
        # k=0 vertical, k=1 horizontal. Coordinates relative to material centroid.
        y,x=np.where(np.diff(padded.astype('i1'),axis=1-k)!=0)
        xy=np.c_[x-k,y-(1-k)]
        variable=1-k
        e=np.zeros(2);e[variable]=step[variable]*.5
        start.append((xy-ctr)*step+e)
        extent.append(np.tile(e,(len(x),1)))
    return np.vstack(start),np.vstack(extent)
def sd(b,p,fill=True):
    q,d,c=b;z=binary_fill_holes(q) if fill else q
    inside=raster(z,p,d,c)
    face,ext=edges(z,d,c)
    dst=np.empty(len(p))
    # Nearest point on all exterior cell sides. Handles disconnected paired shafts.
    for i in range(0,len(p),512):
        g=p[i:i+512]
        u=np.maximum(0,abs(g[:,0,None]-face[:,0])-ext[:,0])
        v=np.maximum(0,abs(g[:,1,None]-face[:,1])-ext[:,1])
        dst[i:i+len(g)]=np.sqrt(np.min(u*u+v*v,axis=1))
    return np.where(inside,-dst,dst)
def check_dist():
    q=np.ones((4,6),bool);q[1:-1,2:-2]=False
    pts=np.array([[0,0],[.03,0],[.06,0],[.09,.08]])
    b=q,np.array([.02,.02]),np.array([3,2])
    assert np.allclose(sd(b,pts),[-.04,-.03,0,.05])
    assert np.allclose(sd(b,pts,False),[.02,-.01,0,.05])
    assert raster(q,pts,*b[1:]).tolist()==[False,True,False,False]
    return True
def rotate(p,d):
    a=np.deg2rad(d)
    return p@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
def audit(name,path,arc=48,save=False,probe_only=False):
    js,z,ids,hit,a,poly=capture(path,arc,save)
    rel=a[:,:,1]/a[:,:,0]-1.
    assert abs(a[:,:,2:4]).max()<2.e-9 and abs(rel).max()<.00015
    T=len(z['time'])
    records=[];tags=[];cloud=[];refs=ET.parse(raw_gait())
    for k,(j,labelname) in enumerate(zip(js,bones)):
        ref=board(refs.find("JOINT[@ID='"+labelname+"']"));b=board(j)
        near=hit[(hit[:,2]==k)&(np.max(abs(hit[:,3:5]),axis=1)<=.235)]
        pt=near[:,3:5]
        x,y=near[:,:2].astype('i4').T
        free=near[:,5:7].min(1)>.030
        d=sd(b,pt);r=sd(ref,pt)
        solid=raster(b[0],pt,b[1],b[2])
        assert np.all((d<=1e-9)|~solid)
        changed=(d<-.005)&(r>.005)&free
        same=(d<-.005)&(r<-.005)&free
        hard=changed.copy()
        if changed.any():
            for angle in [-10.,-5.,5.,10.]:
                p0=rotate(pt[changed],angle)
                hard[changed]&=(sd(b,p0)<-.005)&(sd(ref,p0)>.005)
        def frames(q):return len(np.unique(x[q]))
        def labels(q):return '|'.join(ids[q0] for q0 in np.unique(y[q]))
        subt=dict(animal=name,shaft=labelname,samples=T,n_near=len(pt),n_interior=int(free.sum()),
                  material_points=int(sum(solid&free)),filled_points=int(sum((d<0)&free)),interior_frames=frames((d<0)&free),
                  reference_frames=frames((r<0)&free),deep_frames=frames((d<-.005)&free),material_deep_frames=frames((d<-.005)&solid&free),
                  shared_deep_frames=frames(same),new_frames=frames(changed),new_persistent_frames=frames(hard),
                  novel_paths=labels(changed),all_deep_paths=labels((d<-.005)&free),persistent_paths=labels(hard),
                  worst_mm=d[free].min()*1000 if free.any() else None)
        records.append(subt)
        for ip in np.unique(y):
            v=(y==ip)&free
            if not v.any():continue
            nodes=np.where(v)[0];ix=nodes[np.argmin(d[v])]
            tags.append(dict(animal=name,shaft=labelname,muscle=ids[ip],n=len(nodes),t_min=z['time'][x[ix]],
               x_mm=pt[ix,0]*1e3,y_mm=pt[ix,1]*1e3,margin_mm=d[ix]*1e3,reference_min_mm=r[v].min()*1000,
               deep_frames=frames(v&(d<-.005)),new_frames=frames(v&changed),persistent=frames(v&hard),material_frames=frames(v&solid)))
        cloud.append(np.c_[near[:,:7],d,r,solid,free,changed,hard])
    data=np.vstack(cloud)
    def distinct(q):return len(np.unique(data[q,0]))
    metrics=dict(animal=name,T=T,arc=arc,n_paths=78*T,crossings=len(hit),near=len(data),
           limb_frame_cross=sum(r['interior_frames'] for r in records),deep_limb_frames=sum(r['deep_frames'] for r in records),
           deep_material_limb_frames=sum(r['material_deep_frames'] for r in records),old_deep=sum(r['shared_deep_frames'] for r in records),
           new_limb_frames=sum(r['new_frames'] for r in records),new_consistent_limb_frames=sum(r['new_persistent_frames'] for r in records),
           frames_with_new=distinct(data[:,11]>0),max_length_rel=abs(rel).max(),max_endpoint_m=abs(a[:,:,2:4]).max(),
           max_plane_m=abs(hit[:,7]).max(),source=path[1].relative_to(ROOT).as_posix(),sha=sha(path[1]/'trace.npz'))
    if save:
        # Compact source for the optional rig overlay. Body coordinates remain in the primary archive.
        center=z['states'][::4,list(z['bodies']).index('Trunk'),0]
        poly[:,:,:,0]-=center[:,None,None]
        assert np.isfinite(poly).all() and abs(poly).max()<12
        out=np.rint(poly*2400).astype('<i2')
        np.savez_compressed(OUT/(name+'_paths.npz'),relative=out,names=ids,step=2400.,time=z['time'][::4])
    if not probe_only:
        # Save film and primary inspection clouds, not redundant data in every secondary test.
        if save or name in ['NR30-C2_Q00_disk_G19','NR30-H0_Q00_disk_G19']:
            np.savez_compressed(OUT/(name+'_crossings.npz'),data=data.astype('f4'),names=ids,bones=bones,
                columns=['frame','muscle','shaft','X','Y','from_origin','to_insertion','signed_m','original_m','material','interior','new','angle_stable'])
    return metrics,records,tags,data
def main():
    t0=time.perf_counter()
    OUT.mkdir(exist_ok=True)
    assert check_dist()
    metrics=[];rows=[];paths=[];probes=[]
    sources=catalog()
    for name,d in sources.items():
        save=name in ['Stan','F20','A20','C1','C2','C3','Stan_box085','Stan_disk085','NR30_box085','NR30_disk085']
        r,w,t,u=audit(name,d,48,save)
        print(name,r['deep_limb_frames'],r['new_limb_frames'],r['new_consistent_limb_frames'],r['frames_with_new'],flush=True)
        metrics.append(r);rows+=w;paths+=t
        if name in ('Stan','F20','A20','NR30_disk085','NR30-C2_Q00_disk_G19'):
            f,e,g,v=audit(name,d,96,False,True)
            probes.append(dict(animal=name,T=r['T'],n_paths=f['n_paths'],length_48=r['max_length_rel'],length_96=f['max_length_rel'],
                crossing_gap=f['crossings']-r['crossings'],deep_gap=f['deep_limb_frames']-r['deep_limb_frames'],
                new_gap=f['new_limb_frames']-r['new_limb_frames'],angle_gap=f['new_consistent_limb_frames']-r['new_consistent_limb_frames']))
        table(OUT/'summary.csv',metrics);table(OUT/'shafts.csv',rows);table(OUT/'paths.csv',paths);table(OUT/'subdivision.csv',probes)
    s=dict(traces=len(metrics),trace_frames=sum(r['T'] for r in metrics),paths=sum(r['n_paths'] for r in metrics),
           plane_tests=sum(r['n_paths']*6 for r in metrics),crossings=sum(r['crossings'] for r in metrics),extra_paths=sum(r['n_paths'] for r in probes),
           length_rel=max(r['max_length_rel'] for r in metrics),origin_m=max(r['max_endpoint_m'] for r in metrics),
           plane_m=max(r['max_plane_m'] for r in metrics),elapsed_s=time.perf_counter()-t0)
    writej(OUT/'summary.json',s);checkpoint('path_audit',**s)
    print(s)
if __name__=='__main__':main()