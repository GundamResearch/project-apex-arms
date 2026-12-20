"""CA2. Independent supporting-plane, mass, mesh and force review of all positive cells."""
from motor_cover import *
from effort_score import tessellated
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
def table():
    df=pd.read_csv(CA/'geometry.csv.gz')
    return df[df.accept].reset_index(drop=True)
def ground(b,g,mu=1.,amass=BASEM,safety=1.025):
    tilt=np.deg2rad(g.tilt.to_numpy())
    u=np.cos(tilt);v=-np.sin(tilt)
    assert (u*mu+v>0.).all()
    stop=np.deg2rad(g.stop.to_numpy())
    G=forward(b,[0.,0.,0.])
    a=np.stack([motion(t) for t in g.axis])
    R=Rotation.from_rotvec(stop[:,None]*a).as_matrix()
    T=R[:,None]@G[0]
    O=geom()[0];T[:,:,:,3]+=(O-R@O)[:,None,:]
    J=(R@(G[1][0]-O).T).transpose(0,2,1)+O
    U=(R@G[2][0].T).transpose(0,2,1).copy();U[:,0]=-a
    C=(R@(G[3][0]-O).T).transpose(0,2,1)+O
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
        if j==0:
            term=lambda tag:g[[tag+str(u) for u in range(3)]].values
            mhat=term('Fy')*lateral[:,None]+term('Fz')*up[:,None]+term('G')*amass
            norm=np.linalg.norm(moment,axis=1)
            norm_error=abs(moment-mhat).max()
            assert norm_error<1.e-9
        tau.append(np.sum(U[:,j]*moment,axis=1))
    weight=np.stack(tau,axis=1)
    approx=np.stack([(up*g['up'+str(j)]+lateral*g['inward'+str(j)]+amass*g['gravity'+str(j)]) for j in range(3)],axis=1)
    terr=abs(weight-approx).max()
    assert terr<1.e-9
    recordfile=lambda h:record(int(g['index'].iloc[0]),h)
    rr={d:read_file(recordfile(d))['self_moment'] for d in g.axis.unique()}
    grav=np.array([rr[h] for h in g.axis])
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
    df['effort_norm']=np.maximum(fmax,np.maximum(norm,g.own3*amass)/360.)
    df['range']=g.stop/40.
    return df,dict(count=len(df),support=err,mesh=discrepancy,torque=terr,norm_error=norm_error,checks=len(pick)),conic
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
    c.to_csv(CA/'reference.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    pd.DataFrame(rows).to_csv(CA/'solver.csv',index=False)
    t0=pd.DataFrame(checks)
    assert len(c)==len(data)
    out=dict(norm_error=t0.norm_error.max(),rows=len(c),solves=len(rows),mesh=t0.mesh.max(),support=t0.support.max(),torque=t0.torque.max(),
        guard=c.fore_clear.min(),axial=c.axial_gap.min(),elapsed=perf_counter()-t,stats=log.stats())
    legacy=pd.read_csv(BX/'reference.csv')
    x=c[c.axis==0].sort_values(['index','ratio','kg','vid'])
    y=legacy[(legacy.ratio.isin(ASPECTS))&(legacy.tilt==2.)].sort_values(['index','ratio','kg','vid'])
    cols=list(set(x.columns)&set(y.columns)-{'accept'})
    dif=abs(x[cols].values-y[cols].values)
    assert dif.max()<1.e-8
    out.update(legacy_error=dif.max(),common=len(y))
    put(CA/'audit.json',out)
    print(out)
    trial=c[(c.pose_index==1)&(c.pitch_margin>0.)&(c.effort<=1.)&(c.kg==60.)&(c.ratio==.7)].copy()
    r=pd.DataFrame({q:trial[trial.stop<=q].groupby('axis').size() for q in (40.,50.,60.,70.)})
    print(r.fillna(0).astype(int))
    r.to_csv(CA/'reach60.csv')
if __name__=='__main__':run()
