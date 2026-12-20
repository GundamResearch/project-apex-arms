"""Independent reassembly from covariance tensors and bilateral balanced forces."""
from motor_world import *
from lineage import GEN
from time import perf_counter
import math
def synthetic(n,seed=807354146):
    v=np.random.Generator(np.random.Philox(seed))
    low=np.r_[[a.lo for a in GEN],-70.,-3.]
    high=np.r_[[a.hi for a in GEN],70.,3.]
    low[3]=np.log(pb.build_parcel(90,0).L)
    high[3]=np.log(pb.build_parcel(140,0).L)
    low[5]=np.log(1.2)
    q=v.uniform(low,high,(n,28))
    q[:,27]=v.uniform(-20.,20.,n)
    q[:,5]=v.uniform(np.log(1.45),np.log(1.8),n)
    cfg=np.tile(DEFAULTS,(n,1));cfg[:,5]=v.uniform(.6,1.4,n)
    cfg[:,4]=v.uniform(.45,1.7,n);cfg[:,6]=v.integers(0,2,n)
    cfg[:,13]=v.choice([1.,2.,4.],n)
    what=np.column_stack([v.integers(0,3,n),v.integers(0,20,n)]).astype('i4')
    return q,cfg,what
def reference(q,cfg,what):
    # Work directly on all 25 segment covariances, use total length quantized by nearest absolute span.
    m=np.asarray([pb.build_parcel(k,0).L for k in pb.PERCENT])
    ia=np.argmin(abs(m[None,:]-np.exp(q[:,3,None])),axis=1)
    ib=np.argmin(abs(np.asarray(pb.DELTA)[None,:]-q[:,26,None]),axis=1)
    idx=ia*len(pb.DELTA)+ib
    genes=q[:,:25].copy();genes[:,3]=np.log(m[ia])
    s=body0.tensor(genes,True)
    wt=s['wt'];xyz=s['ctr'];cov=s['V']
    amp=np.zeros(len(q));forces=np.zeros((len(q),11))
    info=pb.pd.read_csv(CA/'reference.csv.gz')
    src={(int(u['index']),ASPECTS.index(u['ratio']),MASS_GRID.index(u['kg']),int(u['axis'])):u
         for u in info[info.pose_index==1].to_dict(orient='records')}
    id_axis=np.argmin(abs(np.asarray(ANGLES)[None,:]-q[:,27,None]),axis=1)
    code=idx+165*id_axis
    for i,p,d,b in pb.types():
        js=np.flatnonzero(idx==i)
        if not len(js):continue
        ph=pb.geom()
        O,P,Q=ph[:3];L=b.lengths
        origin=np.array([O,O+P,O+P+Q])
        extras=np.array([O,O+P*L[0]+b.delta,O+P*L[0]+b.delta+Q*L[1]])
        raw=body0.BASE[12:15]*L
        a=wt[js,12:15].sum(1)
        ma=a/pb.BASEM/s['r'][js];amp[js]=ma*pb.BASEM*cfg[js,13]
        for j in range(3):
            u=ph[1+j];t=u/np.linalg.norm(u)
            base=body0.P0[12+j]-origin[j]
            coef=np.clip((base@u/(u@u)-.25)*2,0.,1.)
            left=extras[j]+base+u*(L[j]-1.)*coef
            new_weight=a*raw[j]/raw.sum()
            radial=np.sqrt(new_weight/(s['r'][js]*raw[j]))
            A=np.outer(t,t)[None,:,:]
            B=A*L[j]+(np.eye(3)-A)*radial[:,None,None]
            new_cov=(B@body0.V0[12+j]@B.transpose(0,2,1))*s['s'][js,None,None]**2
            for k,r in [(12+j,1.),(22+j,-1.)]:
                flip=np.array([1.,r,1.])
                xyz[js,k]=s['s'][js,None]*left*flip
                cov[js,k]=new_cov*flip[:,None]*flip[None,:]
                wt[js,k]=new_weight
        ceilings={h:np.array(tc.read_file(tc.record(i,h))['self_moment']) for h in ANGLES}
        for j in js:
            h=ANGLES[id_axis[j]]
            bounds=ceilings[h]
            v=src.get((int(i),int(what[j,0]),int(what[j,1]),int(h)))
            if v is None or v['pitch_margin']<=0. or v['stop']>40*np.exp(q[j,5]):continue
            ratio=v['ratio'];angle=-np.deg2rad(v['stop'])
            R=pb.Rotation.from_rotvec(-angle*tc.motion(h))
            axes=R.apply(ph[4:7]);axes[0]=-tc.motion(h)
            joints=O+R.apply(np.array([[0.,0.,0.],L[0]*P,L[0]*P+b.delta+L[1]*Q]))
            al=s['s'][j]
            C=O+R.apply(xyz[j,12:15]/al-O)
            pt=O+R.apply(extras[2]+pb.hand()[0][int(v['vid']),:3]-O)
            centre=np.array([v['x'],0.,v['z']])
            normal=(centre-pt)/np.array([ratio,1.,ratio])**2
            normal/=np.linalg.norm(normal)
            angle0=math.atan2(-normal[2],normal[1])
            fz=v['kg']*pb.G0*.5*al**3
            fy=1.025*fz/math.tan(math.atan(cfg[j,4])-angle0)
            f=np.array([0.,fy,fz])
            pressure=f@normal;friction=np.linalg.norm(f-pressure*normal)/pressure
            tau=np.zeros(3)
            for u in range(3):
                M=np.cross(al*(pt-joints[u]),f)
                for k in range(u,3):
                    G=wt[j,k+12]*pb.G0*cfg[j,13]
                    M+=np.cross(al*(C[k]-joints[u]),[0.,0.,G])
                if u==0:total=np.linalg.norm(M)
                tau[u]=M@axes[u]
            muscle=np.exp(q[j,4])
            power=min(muscle,s['bone'][j]**1.5)
            cap=pb.TO*power*cfg[j,5]*al**3
            normal_cap=650.*min(power,np.sqrt(muscle)*np.exp(q[j,6]))*cfg[j,5]*al**2
            w=(bounds*amp[j]*al**4/cap).max()
            effort=max(w,(abs(tau)/cap).max(),pressure/normal_cap)
            if cfg[j,6]>.5:
                maxgravity=pb.G0*np.linalg.norm((C-O).T@wt[j,12:15])*cfg[j,13]*al
                w=max(w,maxgravity/cap[0])
                effort=max(effort,w,total/cap[0])
            forces[j]=[1.,float(effort<=1.),effort,fy,pressure,*tau,w,friction,v['stop']]
    mass=wt.sum(1)
    ctr=np.einsum('ij,ijk->ik',wt,xyz)/mass[:,None]
    aft=xyz-ctr[:,None,:]
    second=cov+aft[:,:,:,None]*aft[:,:,None,:]
    mat=np.einsum('ij,ijkl->ikl',wt,second)
    I=mat.trace(axis1=1,axis2=2)[:,None,None]*np.eye(3)-mat
    return np.c_[mass,ctr,I[:,2,2],I[:,1,1],I[:,0,0],m[ia],amp,s['w'],code,forces]
def run():
    t=perf_counter()
    g,cfg,r=synthetic(32768)
    with Meter(.5) as log:
        log.active='host'
        cpu=Motor(False).probe(g,cfg,r);t1=perf_counter()
        log.active='cuda'
        gpu=Motor(True).probe(g,cfg,r);t2=perf_counter()
        log.active='reference'
        exact=reference(g,cfg,r)
        for z in cpu,gpu:
            np.testing.assert_array_equal(z[:,10:13],exact[:,10:13])
            np.testing.assert_allclose(z,exact,rtol=1.e-10,atol=1.e-10)
            assert np.isfinite(z).all()
    stats=dict(n=len(g),seed=807354146,eligible=int(cpu[:,11].sum()),held=int(cpu[:,12].sum()),
      cpu=float(abs(cpu-exact).max()),gpu=float(abs(gpu-exact).max()),normalized=float((abs(cpu-exact)/np.maximum(1.,abs(exact))).max()),
      backend=float(abs(gpu-cpu).max()),first_probe_s=t1-t,second_probe_s=t2-t1,reference_s=perf_counter()-t2)
    print(stats,flush=True)
    put(CA/'reconstruction.json',stats|dict(device=log.stats()))
if __name__=='__main__':run()
