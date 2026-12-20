"""Independent accounting, XML-to-motion checks and sampled no-slip diagnostics."""
from lab_data import *
from reference import moments,bitmap
from scipy.spatial.transform import Rotation
AU=RES/'body_audit'
def kinematics(name,root,path):
    v=np.load(path/'trace.npz')
    states=v['states'][:,[list(v['bodies']).index(b) for b in BODY]]
    dt=np.diff(v['time'])
    assert np.max(abs(dt-.005))<1e-10
    R=Rotation.from_quat(states[:,:,3:7].reshape(-1,4),scalar_first=True).as_matrix().reshape(len(states),21,3,3)
    max_joint=[]
    for j in root.findall("JOINT[@Type='Hinge']"):
        ia,ib=ID[j.get('Body1ID')],ID[j.get('Body2ID')]
        p1=states[:,ia,:3]+R[:,ia]@xyz(j.get('HingeAnchor'))
        p2=states[:,ib,:3]+R[:,ib]@xyz(j.get('Body2HingeAnchor'))
        max_joint.append(np.linalg.norm(p1-p2,axis=1))
    foot=[]
    for side in ['Left','Right']:
        i=ID[side+'PesDigits']
        sh=states[:,i,:]
        v1=sh[:,7:10];w=sh[:,10:13];rot=R[:,i]
        # Weighted rigid-body velocity at the projected pressure centre. Positions and
        # post-step velocities are sampled; the pre-step contact point has approx. dt lag.
        G=v['grf'][:,0:5] if side=='Left' else v['grf'][:,5:10]
        loaded=G[:,2]>.05*M0*g;W=G[loaded,2]
        cp=np.c_[G[loaded,3:5]/W[:,None],0.*W]
        vel=v1[loaded]+np.cross(w[loaded],cp-sh[loaded,:3])
        raw=np.linalg.norm(vel[:,:2],axis=-1)
        # Check physical support spheres rather than drawn meshes.
        parts=[(xyz(b.get('Position')),float(b.get('Radius'))) for b in root.findall("GEOM[@BodyID='"+BODY[i]+"']")]
        points=np.array([x for x,y in parts]);radii=np.array([y for x,y in parts])
        height=(rot[:,2,:]@points.T)+sh[:,2:3]-radii[None,:]
        actual=height.min(1)
        fr=np.linalg.norm(G[loaded,:2],axis=1)/W
        k=len(sh)//2*2
        # Midpoint error if body poses were only sampled at 100 Hz. The archive keeps 200 Hz.
        bodies=sh[:k+1]
        interp=.5*(bodies[2::2,:3]+bodies[:-2:2,:3])
        mid=np.linalg.norm(interp-bodies[1::2,:3],axis=1)
        foot.append(dict(animal=name,side=side,n_frames=len(loaded),n_loaded=loaded.sum(),loaded_share=loaded.mean(),
          min_sphere_z_mm=actual.min()*1000,median_sphere_z_loaded_mm=np.median(actual[loaded])*1000,ground_95_loaded_mm=np.percentile(abs(actual[loaded]),95)*1000,
          p50_slip_mps=np.median(raw),p95_slip_mps=np.percentile(raw,95),mean_force_weighted_slip_mps=raw@W/W.sum(),
          load_share_slip_gt02=W[raw>.20].sum()/W.sum(),friction_ratio_95=np.percentile(fr,95),midpoint_100Hz_worst_mm=mid.max()*1000,
          max_joint_gap_mm=np.max(max_joint)*1000,max_joint_p95_mm=np.percentile(max_joint,95,axis=1).max()*1000))
    return foot
def audit(name,reg):
    path=folder(reg['records']['nominal'],'local')
    meta=readj(path/'meta.json')
    root=ET.fromstring(gzip.decompress((path/'configuration.xml.gz').read_bytes()))
    a=np.array(meta['a'])
    q=evaluate(a,detail=True)
    rigid=scalar_rig(a)
    data=root.findall("BODY")
    mass=np.array([float(b.get('Mass')) for b in data])
    assert [b.get('ID') for b in data]==BODY
    pos=np.stack([-nvec(b.get('Offset'))-H0 for b in data])
    I=np.stack([moments(b) for b in data])
    cm=mass@pos/mass.sum()
    dd=pos-cm
    Iwhole=I.sum(0)+(np.eye(3)*(mass@np.sum(dd**2,axis=1))-(dd.T*mass)@dd)
    tensor_residual=Iwhole-rigid['full_I']
    assert np.max(abs(rigid['P']-pos))<1e-6 and np.max(abs(mass-rigid['M']))<1.e-6
    z=meta['summary'].get('whole_yaw_delta',0.)
    assert abs(tensor_residual[2,2]-z)<.0001,(name,z,tensor_residual)
    assert abs(mass.sum()-M0)<1e-7 and abs(q['yaw']+z-Iwhole[2,2])<.0001
    assert min(np.linalg.eigvalsh(I).ravel())>0
    # Alternative inventory: multiply actual area at the sampled point by paired joint spacing.
    volume0=volume=0.;shaft=[]
    for i,n in enumerate(BONES):
        b=root.find("JOINT[@ID='"+n+"']")
        original=GS.find("JOINT[@ID='"+n+"']")
        X,dA,_=bitmap(b);X0,dA0,_=bitmap(original)
        group_id=i%3
        side='Right' if i<3 else 'Left'
        jj=['Hip','Knee','Ankle','MTP']
        u,v=[side+t+'Joint' for t in jj[group_id:group_id+2]]
        length=np.linalg.norm(rigid['pivots'][u]-rigid['pivots'][v])
        Lref=np.linalg.norm(np.array(ref['pivots'][u])-ref['pivots'][v])
        volume+=length*len(X)*dA;volume0+=Lref*len(X0)*dA0
        assert abs(len(X)*dA/(len(X0)*dA0)-reg['area'][i%3])<1.e-9
        shaft.append(dict(animal=name,shaft=n,length_m=length,sample_cm2=len(X)*dA*1.e4,ratio=len(X)*dA/(len(X0)*dA0),
              prism_volume_l=length*len(X)*dA*1000,baseline_volume_l=Lref*len(X0)*dA0*1000))
    mu=U*np.array(q['shape']['muscle_ratio'])
    ka=K*np.array(q['shape']['bone_ratio'])
    assert abs(sum(mu)-sum(U))<1e-8 and abs(sum(ka)-sum(K))<1e-8
    assert abs(sum(mu)+sum(ka)+sum(P)-M0)<1e-8
    tax=[]
    for i,k in enumerate(GNAME):
        tax.append(dict(animal=name,group=k,muscle_kg=mu[i],mineral_kg=ka[i],other_kg=P[i],total_kg=mu[i]+ka[i]+P[i]))
    def actuator_volume(x):
        return sum(float(j.get('PCA'))*float(j.get('FibreLength')) for j in x.findall('MUSCLE'))
    row=dict(animal=name,mass_kg=mass.sum(),muscle_kg=sum(mu),mineral_kg=sum(ka),other_kg=sum(P),
         inertia_min=np.linalg.eigvalsh(I).min(),CM_x=cm[0],CM_y=cm[1],CM_z_above_hip=cm[2],CM_z=q['hip']+cm[2],
         pitch_kgm2=Iwhole[1,1],yaw_kgm2=Iwhole[2,2],roll_kgm2=Iwhole[0,0],yaw_local_add= z,leg_volume_L=volume*1000,
         prism_delta_pct=100*(volume/volume0-1.),actuator_m3=actuator_volume(root),actuator_delta_pct=100*(actuator_volume(root)/actuator_volume(GS)-1.),
         head_width= q['shape']['wy'][0],head_depth=q['shape']['dz'][0],length=q['length'],hip=q['hip'],reach=q['reach'])
    return row,shaft,tax,kinematics(name,root,path)
def main():
    out=[];sections=[];resources=[];feet=[]
    for name,reg in registry()[0].items():
        row,s,t,f=audit(name,reg)
        out.append(row);sections+=s;resources+=t;feet+=f
        print(name,'yaw %.4f prism %+.3f%% muscle act %+.5f%% contact (m/s) %.3f loaded p95 %.3f gap %.4f mm'%(row['yaw_kgm2'],row['prism_delta_pct'],row['actuator_delta_pct'],f[0]['mean_force_weighted_slip_mps'],f[0]['p95_slip_mps'],f[0]['max_joint_gap_mm']))
    for fn,records in [('inertias',out),('shafts',sections),('ledgers',resources),('contacts',feet)]:table(AU/(fn+'.csv'),records)
    checkpoint('xml_independent',models=len(out),contacts=len(feet),shaft_measures=len(sections))
if __name__=='__main__':main()