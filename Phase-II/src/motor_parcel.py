"""CA2. Analytical stationary targets. Only accept supporting real points, not synthetic digit spans."""
from motor_cover import *
from scipy.spatial import ConvexHull
from concurrent.futures import ThreadPoolExecutor
import os
@lru_cache
def possibilities(steer):
    out=[]
    q=hand()[0]
    for j,tilt in enumerate(TILTS):
        gamma=np.deg2rad(tilt)
        n=np.array([0.,np.cos(gamma),-np.sin(gamma)])
        az=Rotation.from_rotvec(np.deg2rad(np.linspace(0.,PEAK,2881))[:,None]*(-motion(steer))).apply(n)
        ix=np.unique(np.argmax(az@q[:,:3].T,axis=1))
        for i in ix:
            if q[i,3]>0:out.append((j,int(i)))
    return out
@lru_cache
def spec0(steer):
    return pd.DataFrame([dict(tilt=TILTS[j],vid=i,ratio=r,kg=k) for (j,i),r,k in product(possibilities(steer),ASPECTS,MASS_GRID)])
@lru_cache
def hull_tri(j):
    v=arm.bones()[j][0]
    return v[ConvexHull(v).vertices]
def coordinate_envelope(vertices,starts,angles,axis,n):
    # Upper support over the whole interval for each of many end angles.
    c=(vertices@axis)*(axis@n)
    a=vertices@n-c;b=np.cross(axis,vertices)@n
    phase=np.arctan2(b,a)%(2*np.pi)
    values=a[:,None]*np.cos(angles)+b[:,None]*np.sin(angles)
    rows=np.where(phase[:,None]<=angles,np.hypot(a,b)[:,None],np.maximum(a[:,None],values))+c[:,None]
    return rows.max(0)+starts@n
def raw_table(args):
    i,p,d,b,steer,ceiling=args
    h0=spec0(steer).copy()
    h0['axis']=steer;h0['arc']=ceiling
    h0['index']=i;h0['percent']=p;h0['delta']=d;h0['length']=b.L
    H,O,U=hand()[0],geom()[0],motion(steer)
    V,J,X,C=position(b,0.)
    v=H[h0.vid,:3]+J[2]-O
    scale=h0.ratio.values;r=(h0.kg.values/(4*np.pi*950*scale**2/3.))**(1/3)
    ang=np.deg2rad(h0.tilt.values);co=1./np.sqrt(1.+(scale*np.tan(ang))**2);si=-co*scale*np.tan(ang)
    c=(v@U)*U[1];a=v[:,1]-c;z=np.cross(U,v)[:,1]
    # Ascending crossings. Ignore grazing roots and those before the approach.
    u=(-r*co-O[1]-c)/np.hypot(a,z)
    stop=(np.arctan2(z,a)-np.arccos(np.clip(u,-1.,1.)))%(2*np.pi)
    valid=(abs(u)<1.)&(stop>0.)&(stop<=np.deg2rad(ceiling))
    h0['stage']=np.where(valid,1,0)
    h0['stop']=np.where(valid,np.rad2deg(stop),np.nan)
    def subset(a):return np.ascontiguousarray(a[valid])
    idx=np.flatnonzero(valid)
    if not len(idx):return h0
    stop=stop[idx];scale,r,ang,co,si=map(subset,[scale,r,ang,co,si])
    v=v[idx]
    Y=Rotation.from_rotvec(stop[:,None]*U).as_matrix()
    X[0]=-U
    joints=Y@(J-O).T
    joints=joints.transpose(0,2,1)+O
    axes=(Y@X.T).transpose(0,2,1)
    centers=(Y@(C-O).T).transpose(0,2,1)+O
    n=np.stack([np.zeros_like(stop),np.cos(ang),-np.sin(ang)],axis=1)
    Rn=np.einsum('ikj,ik->ij',Y,n)
    dest=np.einsum('ijk,ik->ij',Y,v)+O
    assert abs(dest[:,1]+r*co).max()<1.e-12
    offset=r*scale*si;M=np.stack([dest[:,0],stop*0.,dest[:,2]+offset],axis=1)
    dot=lambda a,w:np.einsum('ij,ij->i',a,w)
    # Relative dot products avoid subtracting an unknown global offset.
    finger=H[:,:3]+J[2]-O
    excess=np.max(finger@Rn.T,axis=0)-dot(Rn,v)
    rate0=np.min(finger@np.cross(n,U).T,axis=0)
    rate1=np.min(finger@np.cross(Rn,U).T,axis=0)
    speed=np.minimum(rate0,rate1)
    ok=(excess<1.e-12)&(speed>1.e-6)
    stages=np.ones(len(idx),'i4');stages[ok]=2
    # Full motion of upper arm and forearm. Always take an outer envelope of all vertices.
    crit=[]
    for k in range(2):
        bones0=V[k][ConvexHull(V[k]).vertices]-O
        hi=coordinate_envelope(bones0,O,stop,U,np.array([1.,0.,0.]))
        lateral=-coordinate_envelope(bones0,O,stop,U,EY)
        top=coordinate_envelope(bones0,O,stop,U,EZ)
        bottom=-coordinate_envelope(bones0,O,stop,U,-EZ)
        dx=np.maximum(0.,M[:,0]-hi)
        dz=np.maximum(0.,np.maximum(bottom-M[:,2],M[:,2]-top))
        separation=(np.sqrt((dx/scale)**2+lateral**2+(dz/scale)**2)-r)*np.minimum(1.,scale)
        crit.append(separation)
    gap=np.minimum(*crit)
    ok&=(gap>.0001);stages[ok]=3
    a=hull('narrow')
    distances=M@a[:,:3].T+a[:,3]
    radius=r[:,None]*np.sqrt(a[:,[1]].T**2+scale[:,None]**2*(a[:,0]**2+a[:,2]**2))
    throat=(distances-radius).max(1)
    ok&=(throat>.04)&(M[:,0]-scale*r>1.2)&(M[:,0]+scale*r<3.65)&(M[:,2]-scale*r> -HIPS+.04)&(M[:,2]+scale*r<-.12)
    stages[ok]=4
    # Nominal lever arms for unit inward and upward force. Body scale handled at runtime.
    lever=np.cross(axes,dest[:,None]-joints)
    w=condition(b)[4:];w/=w.sum()
    grav=[]
    for k in range(3):
        z=np.cross(axes[:,k,None,:],centers[:,k:]-joints[:,k,None])[:,:,2]
        grav.append(G0*z@w[k:])
    # Sufficient interval for one degree of pitch, using all hull points.
    # Cover both perturbation directions by an arc-length bound on the normal.
    drift=2.*np.sin(np.deg2rad(.5))*np.sin(ang)
    window=np.zeros(len(idx))
    for k in np.flatnonzero(ok):
        j0=h0.vid.values[idx[k]]
        sep=finger-finger[j0]
        displace=sep@Rn[k]+np.linalg.norm(sep,axis=1)*drift[k]
        displace[j0]=-np.inf;window[k]=-displace.max()
    h0.loc[idx,'stage']=stages
    data=dict(x=M[:,0],z=M[:,2],half=r,y=dest[:,1],sin_lat=si,dx=offset,u=n[:,1],v=n[:,2],pitch_margin=window,
        wrist=excess,speed=speed,fore_clear=gap,thorax=throat)
    for k in range(3):
        data['inward'+str(k)]=lever[:,k,1];data['up'+str(k)]=lever[:,k,2];data['gravity'+str(k)]=grav[k]
    # 3D resultant shoulder moment for a stricter sensitivity screen.
    P=dest-O;G=np.einsum('ijk,j->ik',centers-O,w)
    for lab,r0 in [('Fy',np.cross(P,EY)),('Fz',np.cross(P,EZ)),('G',G0*np.cross(G,EZ))]:
        for j in range(3):data[lab+str(j)]=r0[:,j]
    data['own3']=np.linalg.norm((C-O).T@w)*G0*np.ones(len(P))
    names=list(data)
    h0[names]=np.nan;h0.loc[idx,names]=np.stack(list(data.values()),axis=1)
    return h0
def run(limit=None):
    t0=perf_counter()
    assert get(CA/'design.json')==full_table()
    if limit is None:
        limits=pd.read_csv(CA/'arcs.csv')
    else:limits=pd.DataFrame([dict(index=i,axis=h,stop=72.) for i in range(limit) for h in ANGLES])
    source=list(types())
    rows=[]
    for item in limits.itertuples(index=False):
        if limit is None:assert sha(record(item.index,item.axis))==item.sha
        rows.append((*source[item.index],item.axis,item.stop))
    for h in ANGLES:print(h,possibilities(h),flush=True)
    store=[];n0=int(os.environ.get('APEX_JOBS','8'))
    with ThreadPoolExecutor(n0) as service:
        for j,a in enumerate(service.map(raw_table,rows)):
            store.append(a)
            if j%200==199:print(j+1,len(a),sum((q.stage==4).sum() for q in store),round(perf_counter()-t0,2),flush=True)
    f=pd.concat(store,ignore_index=True)
    d=f[f.stage==4].copy().reset_index(drop=True)
    cols=['index','kg','ratio','tilt','axis']
    assert not d.duplicated(cols+['vid']).any()
    d['pose_index']=d.groupby(cols).stop.rank(method='first').astype('i4')
    if limit is not None:return d
    f[cols+['vid','stage']].to_csv(CA/'attempts.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    print(f.stage.value_counts(),flush=True)
    legacy=pd.read_csv(BX/'reference.csv')
    baseline=legacy[(legacy.ratio.isin(ASPECTS)) & (legacy.tilt==2.)].copy()
    new=d[d.axis==0].copy()
    ids=['index','ratio','tilt','kg','vid']
    inspect=[k for k in new if k in baseline and k not in ids]
    x=new.sort_values(ids);y=baseline.sort_values(ids)
    np.testing.assert_allclose(x[ids].values,y[ids].values,atol=1.e-13,rtol=0.)
    err=abs(x[inspect].values-y[inspect].values).max()
    assert err<1.e-9
    with Meter(.5) as log:
        log.active='axial'
        bar=axis()
        iz=np.stack([d.x,d.z,1./d.ratio,1./d.ratio,np.full(len(d),.12),d.half],axis=1)
        from skeletal_bvh import sphere_contact
        import skeletal_bvh as sk
        print('inspect',len(d),flush=True)
        # Direct CUDA test using the exact continuous triangle query from BV4C.
        def object_query(x,dev):
            if dev:
                va=bar.device[0];xo=cp.asarray(x,'f8',order='C')
                out=cp.empty((len(x),2),'f8')
                sk.kernel(True,1,len(x),va,bar.device[1],xo,out,bar.offset)
                return out.get()
            out=np.empty((len(x),2),'f8')
            sk.kernel(False,1,len(x),bar.v,bar.b,x,out,bar.offset)
            return out
        ans=object_query(iz,True)
        sub=np.unique(np.linspace(0,len(d)-1,41,dtype=int))
        np.testing.assert_array_equal(ans[sub],object_query(iz[sub],False))
        d['axial_gap']=ans[:,0]*np.minimum(1.,d.ratio)
        d['accept']=d.axial_gap>1.e-4
        d.to_csv(CA/'geometry.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    put(CA/'targets.json',dict(legacy=len(x),residual=err,candidates=[possibilities(h) for h in ANGLES],raw=len(f),stages=f.stage.value_counts().to_dict(),
       placements=len(d),accept=int(d.accept.sum()),pitch=int((d.accept&(d.pitch_margin>0.)).sum()),meter=log.stats(),wall=perf_counter()-t0))
    print('accepted',d.accept.sum(),d.axial_gap.min(),round(perf_counter()-t0,2),flush=True)
if __name__=='__main__':run()
