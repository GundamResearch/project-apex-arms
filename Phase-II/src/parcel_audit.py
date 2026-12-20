"""BX2. Independent supporting-plane, mass, mesh and force review of all positive cells."""
from parcels import *
from effort_score import tessellated
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
def table():
    df=pd.read_csv(BX/'geometry.csv')
    return df[df.accept].reset_index(drop=True)
def ground(b,g,mu=1.,amass=BASEM,safety=1.025):
    tilt=np.deg2rad(g.tilt.to_numpy())
    u=np.cos(tilt);v=-np.sin(tilt)
    assert (u*mu+v>0.).all()
    stop=np.deg2rad(g.stop.to_numpy())
    data=forward(b,np.stack([-stop,stop*0.,stop*0.],axis=1))
    T,J,U,C=data
    V=arm.bones()[2][0];idx=hand()[1][g.vid.to_numpy()]
    Y=T[:,2,:,:3]
    pt=np.einsum('ijk,ik->ij',Y,V[idx])+T[:,2,:,3]
    rad=(g.kg.to_numpy()/(4*np.pi*950*g.ratio.to_numpy()**2/3.))**(1./3.)
    o=np.c_[g.x,np.zeros(len(g)),g.z]
    dist=o-pt
    sides=np.c_[g.ratio,np.ones(len(g)),g.ratio]
    normal=dist/sides**2;normal/=np.linalg.norm(normal,axis=1,keepdims=True)
    vec=np.einsum('ijk,ij->ik',Y,normal)
    slack=np.zeros(len(g))
    for z in range(0,len(g),80):
        sub=slice(z,z+80)
        slack[sub]=(V@vec[sub].T).max(0)-np.sum(V[idx[sub]]*vec[sub],1)
    assert (dist[:,2]<0.).all()
    err=max(abs(slack).max(),abs(np.linalg.norm(dist/sides,axis=1)-rad).max(),
            abs(normal-np.c_[u*0.,u,v]).max(),abs(pt[:,1]-g.y).max())
    assert err<1.e-10
    # Direct distance to all triangles in the three right segments.
    tr=T.copy();tr[:,:,:,3]-=o[:,None,:]
    tx=np.ascontiguousarray(tr/sides[:,None,:,None])
    t=tessellated(b,tx)
    pick=np.unique(np.linspace(0,len(g)-1,3,dtype=int))
    np.testing.assert_allclose(t[pick,:2],tessellated(b,tx[pick],False)[:,:2],atol=1.e-13,rtol=1.e-12)
    discrepancy=float(abs(t[:,0]-rad).max());assert discrepancy<1.e-11
    up=g.kg.to_numpy()*G0*.5
    lateral=up*safety*(u-mu*v)/(v+mu*u)
    F=np.c_[np.zeros(len(g)),lateral,up]
    H=np.sum(F*normal,axis=1)
    mu0=np.linalg.norm(F-normal*H[:,None],axis=1)/H
    assert mu0.max()<mu and H.min()>0.
    weights=condition(b,kg=amass)[4:]
    arm_force=np.array([0.,0.,G0])[None,:]*weights[:,None]
    tau=[]
    for j in range(3):
        moment=np.cross(pt-J[:,j],F)+np.cross(C[:,j:]-J[:,j,None],arm_force[None,j:]).sum(1)
        tau.append(np.sum(U[:,j]*moment,axis=1))
    weight=np.stack(tau,axis=1)
    approx=np.stack([(up*g['up'+str(j)]+lateral*g['inward'+str(j)]+amass*g['gravity'+str(j)]) for j in range(3)],axis=1)
    terr=abs(weight-approx).max()
    assert terr<1.e-9
    a=get(arcfile(int(g['index'].iloc[0])))
    grav=np.array(a['self_moment'])
    eff=np.maximum(abs(weight),amass*grav)/TO
    fmax=np.maximum(H/650.,eff.max(1))
    conic=[]
    for j in pick:
        tr=np.cross(U[j],pt[j]-J[j])
        own=weight[j]-tr@F[j]
        stat=conic_effort(tr,own,TO,mu,650.,-dist[j],normal[j],g.kg.iloc[j])
        assert stat['required']<=fmax[j]+1.e-7
        conic.append(dict(id=int(g.index[j]),fixed=fmax[j],**stat))
    df=g.copy();df['pressure']=H;df['mu_required']=mu0
    df['squeeze']=lateral
    df[['shoulder','elbow','wrist_tau']]=weight
    df['effort']=fmax
    df['range']=g.stop/40.
    return df,dict(count=len(df),support=err,mesh=discrepancy,torque=terr,checks=len(pick)),conic
def run():
    t=perf_counter()
    data=table()
    groups=dict(list((int(g),x) for g,x in data.groupby('index')))
    curves=[];checks=[];rows=[]
    with Meter(.5) as log:
        for i,p,d,b in types():
            if i not in groups:continue
            log.active=str(i)
            q,e,s=ground(b,groups[i])
            curves.append(q);checks.append(e);rows+=s
            if i%20==19:print(i+1,len(curves),round(perf_counter()-t,1),flush=True)
    c=pd.concat(curves).sort_index()
    c.to_csv(BX/'reference.csv',index=False)
    pd.DataFrame(rows).to_csv(BX/'solver.csv',index=False)
    t0=pd.DataFrame(checks)
    assert len(c)==len(data)
    out=dict(rows=len(c),solves=len(rows),mesh=t0.mesh.max(),support=t0.support.max(),torque=t0.torque.max(),
        guard=c.fore_clear.min(),axial=c.axial_gap.min(),elapsed=perf_counter()-t,stats=log.stats())
    metrics=[]
    for excursion in [1.,1.25,1.50,1.75,1.80]:
        for tilt in NORMALS:
            a=c[(c.tilt==tilt)&(c['range']<=excursion)]
            z=a[(a.pitch_margin>0.)&(a.effort<=1.)]
            metrics.append(dict(rom=excursion,tilt=tilt,poses=len(a),passive=len(z),assignments=z['index'].nunique(),
                baseline=len(z[(z.percent==100)&(z.delta==0)]),minimum_kg=z.kg.min(),maximum_kg=z.kg.max()))
    m=pd.DataFrame(metrics)
    m.to_csv(BX/'nominal.csv',index=False)
    put(BX/'verification.json',out)
    print({k:v for k,v in out.items() if k!='stats'},flush=True)
    print(m.to_string(index=False))
if __name__=='__main__':run()
