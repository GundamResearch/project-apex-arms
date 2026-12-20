"""Pre-screened solid contacts for the live client. No interpolated contacts.
The browser recomputes forces and torque limits for an explicit user-selected object.
"""
from gallery_body import *
from gallery_planet import blob
import motor_parcel as mp
from scipy.spatial import ConvexHull
import io,base64
# Include all trajectories for which the ray, support plane and rigid motion have passed.
# Apply positive margin and the angular, muscular and force screens separately.
PACK=['stop','x','z','half','y','dx','u','v','pitch_margin']
DISTINCT=[key+str(j) for j in range(3) for key in ('inward','up','gravity')]+[key+str(j) for key in ('Fy','Fz','G') for j in range(3)]+['own3']
CUTS_GALLERY=[(60.,1.,1.,0.),(70.,.65,.8,1.),(40.,1.35,1.15,0.),(58.,1.2,1.5,1.)]
def position_ids(i):
    p=LIB/'Source/cabinet.json'
    a=get(p);labels={}
    ids=mp.hand()[1]
    with np.load(LIB/'Source/cabinet.npz') as archive:
        for j,x in enumerate(a['objects']):
            if x['arm']!=2:continue
            group=archive[x['code']+'idx']
            chosen=np.where(np.isin(group,ids[i]))[0]
            for v in chosen:labels[int(group[v])]=[j,int(v)]
    z={str(h):labels[int(ids[h])] for h in i}
    assert len(z)==len(i)
    return z
def derive():
    x=pd.read_csv(CA/'reference.csv.gz')
    col=x.columns.tolist()
    assert (x.pose_index==1).all() and (x.tilt==2.).all()
    a,b=tables_m()
    assert a.shape==(1815,3,20,24)
    code=np.searchsorted(ANGLES,x.axis)*165+x['index'].to_numpy()
    s=np.searchsorted(ASPECTS,x.ratio);r=np.searchsorted(MASS_GRID,x.kg)
    key=(code*3+s)*20+r
    assert len(set(key))==len(x)
    assert (x['stage']==4).all()
    assert abs(x.stop.values-a[code,s,r,0]).max()<1.e-11
    v=x.vid.to_numpy()
    pairs=np.c_[key,v]
    g=pb.geom()
    raw=mp.arm.bones()[2][0]
    hull=ConvexHull(raw);surface=raw[hull.vertices]
    meta=position_ids(np.unique(v))
    space={'angle':ANGLES,'steer':[tc.motion(k).tolist() for k in ANGLES],
           'loads':MASS_GRID,'ratio':ASPECTS,'normal':2.,'azimuth':320.,'arms':[],
           'contacts':meta,'supports':{str(j):raw[mp.hand()[1][j]].tolist() for j in np.unique(v)},
           'hull':surface.tolist(),'guard':blob(b[:,13:16].astype('<f8')),'n':len(key),
           'joints':PACK+DISTINCT,'mesh':blob(pairs.astype('<i4')),'source':sha(CA/'reference.csv.gz')}
    for i,p,d,y in pb.types():
        T,J,U,C=mp.forward(y,np.zeros(3))
        # Same modelling convention as the body program with area and grip at their reference multipliers.
        kg=.5*y.L*(4.+2.*np.sqrt(y.L)+(ax.A-6.))
        w=mp.condition(y,kg=kg)[4:]
        space['arms'].append(dict(percent=p,shift=d,L=y.L,lengths=y.lengths.tolist(),mass=kg,
          distribution=w.tolist(),origins=J[0].tolist(),centres=C[0].tolist(),axes=U[0].tolist(),matrices=T[0].tolist(),
          raw=[pb.P,pb.Q,pb.R],top=float(min(1.,y.L**.75))))
    # For orientation zero the production code retains the earlier table's roundoff.
    # Carry those coefficients into the client and validate with a separate full replay here.
    u=np.c_[x[PACK].values,a[code,s,r,3:12],a[code,s,r,14:24]]
    u[:,[0,6,7,8]]=a[code,s,r][:,[0,1,2,13]]
    assert u.shape==(len(x),len(space['joints']))
    space['rows']=blob(u.astype('<f8'))
    out=save_js(WEB/'survey.js','APX_SURVEY',space)
    print('contacts',out,len(key),len(surface),meta)
    return out
def cases():
    # Compare all candidate cells at four user-accessible settings with the shared CPU and CUDA engine.
    root=Path(os.environ['APEX_WORK'])/'tmp/lab';root.mkdir(exist_ok=True,parents=True)
    i,j,k=np.indices((1815,3,20)).reshape(3,-1)
    n=len(i)
    q=np.zeros((n,28))
    q[:,:26]=G0
    q[:,3]=np.log(np.array([b.L for _,_,_,b in pb.types()])[i%165])
    q[:,26]=(i%15-7)*10.
    q[:,27]=(i//165-5)*4.
    cfg=np.tile(DEFAULTS,(n,1))
    obj=np.column_stack((j,k)).astype('i4')
    c=Interference(False);d=Interference(True)
    refs=[]
    for p,(rom,friction,strength,norm) in enumerate(CUTS_GALLERY):
        cfg[:,4]=friction;cfg[:,5]=strength;cfg[:,6]=norm
        q[:,5]=np.log(rom/40.)
        cpu=c.probe(q,cfg,obj);gpu=d.probe(q,cfg,obj)
        np.testing.assert_array_equal(cpu[:,10],i)
        np.testing.assert_array_equal(cpu[:,11:13],gpu[:,11:13])
        np.testing.assert_allclose(cpu,gpu,rtol=1.e-10,atol=1.e-10)
        # permit compact validation of all masks, effort values, actions and moments
        out=cpu[:,[11,12,13,14,15,16,17,18,19,20,21]].astype('<f8')
        file=root/f'ref_{p}.dat';out.tofile(file)
        refs.append(dict(rom=rom,mu=friction,power=strength,strict=bool(norm),n=n,
            present=int(out[:,0].sum()),hold=int(out[:,1].sum()),file=file.name,sha=sha(file),
            cuda_delta=float(np.max(abs(cpu-gpu)/np.maximum(1.,abs(cpu))))))
        print(refs[-1],flush=True)
    put(root/'probe.json',dict(rows=refs))
    return refs
if __name__=='__main__':
    manifest=derive()
    checks=cases()
    put(LIB/'Validation/engine.json',dict(web=manifest,reference=checks))
