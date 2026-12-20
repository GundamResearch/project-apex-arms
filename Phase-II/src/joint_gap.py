"""BV5A. Translation required to remove the elbow overlap in a specified direction."""
from skeletal_bvh import *
from scipy.spatial import ConvexHull
CLEARANCE=OUTBV/'clearance'
SHIFT0=sc.direction([.514,-.306,-.802])
def fit():
    # A separating plane direction in forearm coordinates under rigid rotation.
    O,p,q,d,u,v,w,t=geom();J=O+p
    with np.load(TRAITS/'limb_support.npz') as data:
        A=data['RightArm']-J;B=data['RightForearm']-J
    out=[]
    for degrees in [-12,0,10,20,30,40,45,50,60,70,80,90]:
        r=Rotation.from_rotvec(np.deg2rad(degrees)*v);Y=r.apply(B)
        t=ConvexHull((A[:,None,:]-Y[None,:,:]).reshape(-1,3))
        f=t.equations[t.equations[:,3].argmax()]
        n=r.inv().apply(f[:3])
        if not degrees:np.testing.assert_array_equal(n.round(3),[.514,-.306,-.802])
        out.append(dict(degrees=degrees,distance=-f[3],x=n[0],y=n[1],z=n[2],normal_gap=np.linalg.norm(n-SHIFT0)))
    return out
def corrections(angles,lengths,axis=SHIFT0,device=True):
    a=np.zeros((len(angles),3));a[:,1]=np.deg2rad(angles)
    f=pure(a);b=relative(f[:,1],f[:,0])
    positions=b[:,None,:,:].repeat(len(lengths),axis=1)
    delta=(b[:,:,:3]@axis)[:,None,:]*lengths[None,:,None]
    positions[:,:,:,3]+=delta
    u=contact(limb(1),limb(0),positions.reshape(-1,3,4),device)
    return u[:,0].reshape(len(angles),len(lengths))
def scan():
    CLEARANCE.mkdir(exist_ok=True,parents=True)
    dump(CLEARANCE/'convex.csv',fit())
    a=np.unique(np.r_[np.arange(-12.,90.01,.25),np.arange(81)*1.125,np.arange(81)*1.125-12.])
    a.sort()
    base=np.array([1.,0.,0.]);q=sc.direction(np.cross(base,SHIFT0));w=np.cross(SHIFT0,q)
    directions=[SHIFT0]+[SHIFT0*np.cos(np.deg2rad(k))+v*np.sin(np.deg2rad(k)) for k in (5,15,30) for v in (q,-q,w,-w)]
    records=[];t=perf_counter()
    with Meter(.4) as log:
        for j,h in enumerate(directions):
            log.active='gap'+str(j)
            length=np.arange(0,35.001,.125 if j==0 else 1)*.001
            count=corrections(a,length,h)
            sparse=corrections(a[::71],length[::9],h,False)
            np.testing.assert_array_equal(count[::71,::9],sparse)
            clear=count==0
            start=np.where(clear.any(1),length[clear.argmax(1)],np.nan)
            reverse=((np.diff(clear.astype(int),axis=1)<0).any(1)).sum()
            records.append(dict(key=j,x=h[0],y=h[1],z=h[2],radians=np.arccos(np.clip(SHIFT0@h,-1.,1.)),
                attempts=count.size,rows=len(count),minimum=np.nanmin(start),maximum=np.nanmax(start),
                nonmonotone=int(reverse),not_clear=int((~clear.any(1)).sum()),
                pass17=int(clear[:,np.argmin(abs(length-.017))].sum()),pass18=int(clear[:,np.argmin(abs(length-.018))].sum()),
                pass22=int(clear[:,np.argmin(abs(length-.022))].sum()),pass32=int(clear[:,np.argmin(abs(length-.032))].sum())))
            np.savez_compressed(CLEARANCE/f'space_{j:02d}.npz',axis=h,degrees=a,length=length,pairs=count.astype('i4'))
            if j==0:
                pd.DataFrame(dict(degrees=a,distance=start,initial=count[:,0])).to_csv(CLEARANCE/'transition.csv',index=False)
            print(j,records[-1]['minimum'],records[-1]['maximum'],records[-1]['pass18'],len(a),round(perf_counter()-t,2),flush=True)
    dump(CLEARANCE/'angles.csv',records)
    put(CLEARANCE/'qa.json',dict(device=model(),meter=log.stats(),tested=int(sum(d['attempts'] for d in records)),duration=perf_counter()-t))
if __name__=='__main__':scan()