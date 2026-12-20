"""BV4A. Use every original surface triangle to measure intrusion at selected poses."""
from pinch import *
import arm_surface as arm
from scipy.spatial import ConvexHull
MESH=OUTBV/'surface'
ALIAS={'broad':'wide','trunk':'long','compact':'compact'}
BPD=OUT/'ecosystem/worlds/swept/base/contacts'
@lru_cache
def components():
    x=[];e=[];mark=[];n=0
    for i,(v,f,cl,name) in enumerate(arm.bones()):
        x.append(v);e.append(np.c_[np.full(len(f),i,'i4'),f+n]);n+=len(v)
        mark.extend(np.array(name)[cl[f[:,0]]].tolist())
    return np.ascontiguousarray(np.concatenate(x)),np.ascontiguousarray(np.concatenate(e),'i4'),np.array(mark)
def frames(ang,length,C,axes,mirrored=False):
    # Transform original world coordinates of the vertices. Scaling around shoulder
    # applies to the complete arm, including folded digits.
    O,p,q,b,u,v,w,_=geom('basis')
    length=np.array(length).reshape(-1,1)
    A,B,D=[Rotation.from_rotvec(x[:,None]*y) for x,y in zip(ang.T,[u,v,w])]
    R=[A,A*B,A*B*D]
    J=A.apply(p)*length+O;K=(A*B).apply(q)*length+J
    a0=np.stack([r.as_matrix() for r in R],1)*length[:,:,None,None]
    centres=np.stack([np.broadcast_to(O,K.shape),J,K],1)
    slide=centres-np.einsum('ijkl,jl->ijk',a0,np.stack([O,O+p,O+p+q]))
    if mirrored:
        a0=a0*np.array([1,-1,1])[None,None,:,None]
        slide=slide*np.array([1,-1,1])
    return np.ascontiguousarray(np.concatenate([a0,(slide-C[:,None,:])[...,None]],axis=3)/axes[:,None,:,None])
@lru_cache
def compiled(dev):
    v,e,n=components()
    code=(ROOT/'src/types.h').read_text()+f'\n#define NTRI {len(e)}\n'+(ROOT/'src/mesh_margin.h').read_text()
    if dev:return gpu(code,['margins'])[0],cp.asarray(v),cp.asarray(e)
    f=cpu(code).margins;f.restype=None
    return f,v,e
def run_distance(w,dev=True):
    f,v,q=compiled(dev)
    if dev:
        out=cp.empty((len(w),3),'f8')
        a=cp.asarray(w)
        for i in range(0,len(w),4096):
            n=min(len(w)-i,4096)
            f((n,),(128,),(a[i:],v,q,out[i:],np.int32(n)))
        return out.get()
    out=np.empty((len(w),3),'f8')
    f(ptr(w),ptr(v),ptr(q),ptr(out),ct.c_int(len(w)))
    return out
def m2(a,b):return np.einsum('ij,ij->i',a,b)
def independent(a):
    v,e,n=components()
    # Solve the closest-point unconstrained two-variable least-squares
    # problem on each face. If outside, minimize along all three finite edges.
    w=np.empty_like(v)
    for j in range(3):
        m=np.unique(e[e[:,0]==j,1:].reshape(-1))
        w[m]=v[m]@a[j,:,:3].T+a[j,:,3]
    x,y,z=[w[e[:,k]] for k in [1,2,3]]
    v1=y-x;v2=z-x
    aa=m2(v1,v1);ab=m2(v1,v2);bb=m2(v2,v2)
    ax=m2(v1,x);bx=m2(v2,x)
    den=aa*bb-ab*ab
    assert np.all(den>0.)
    t=(ab*bx-bb*ax)/den;r=(ab*ax-aa*bx)/den
    values=[np.linalg.norm(x+t[:,None]*v1+r[:,None]*v2,axis=1)+1.e5*((t<0)|(r<0)|(r+t>1))]
    for x0,y0 in [(x,y),(x,z),(y,z)]:
        b=y0-x0
        values.append(np.linalg.norm(x0-np.clip(m2(b,x0)/m2(b,b),-1.,0.)[:,None]*b,axis=1))
    return np.min(values),np.linalg.norm(w,axis=1).min()
def convert(t):
    if 'theta1' in t:
        ang=np.deg2rad(t[['theta1','theta2','theta3']].to_numpy())
        C=np.c_[t.x,np.zeros(len(t)),t.z]
        axes=np.stack([np.array([float(SIZES[v][0]),1.,float(SIZES[v][1])]) for v in t['shape']])
        b=t.b.to_numpy();L=t.L.to_numpy()
    else:
        O=geom('basis')[0]
        ang=pose_table('basis')[1][t.pose.astype(int)]
        C=np.c_[t.X+O[0],np.zeros(len(t)),O[2]-t.H]
        axes=np.stack([np.array([float(SIZES[ALIAS[v]][0]),1.,float(SIZES[ALIAS[v]][1])]) for v in t.case])
        np.testing.assert_allclose(axes[:,[0,2]]*t[['ax','az']].values,1.)
        b=t.radius.to_numpy();L=t.length.to_numpy()
    return frames(ang,L,C,axes),axes,b
def record(t):
    w,axes,b=convert(t)
    start=perf_counter();u=run_distance(w)
    dt=perf_counter()-start
    iy=np.unique(np.linspace(0,len(w)-1,160).round().astype(int))
    z=run_distance(w[iy],False)
    cpu_gpu=np.max(abs(u[iy,:2]-z[:,:2]))
    np.testing.assert_array_equal(u[iy,:2],z[:,:2])
    assert np.all(u[:,0]<=u[:,1]+1.e-10)
    vals=np.array([independent(w[j]) for j in iy[::8]])
    err=float(np.max(abs(u[iy[::8],:2]-vals)))
    assert err<1.e-9
    margin=u[:,0]-b
    scale=np.ones(len(w)) if 'theta1' in t else t.linear.to_numpy()
    out=pd.DataFrame(dict(margin=margin,vertex=u[:,1]-b,face=u[:,2].astype(int),
         controlling_bone=components()[2][u[:,2].astype(int)],linear_scale=scale,
         penetration_low=np.maximum(0.,-margin)*axes.min(1),
         penetration_high=np.maximum(0.,-margin)*axes.max(1),
         gap_low=np.maximum(0.,margin)*axes.min(1),gap_high=np.maximum(0.,margin)*axes.max(1)))
    for threshold in [.00001,.005,.015,.035]:
        out[f'fail{threshold}']=out.penetration_low>threshold
        out[f'clear{threshold}']=out.penetration_high<=threshold
    meta=dict(rows=len(w),triangles=len(components()[1]),pairs=len(w)*len(components()[1]),
              duration=dt,checked=int(len(iy)),cpu_gpu=cpu_gpu,projection=len(vals),error=err,
              error_m=float((abs(u[iy[::8],0]-vals[:,0])*axes[iy[::8]].max(1)*scale[iy[::8]]).max()))
    return out,meta
def stats(d,k):
    r=dict(name=k,n=len(d),inside_vertices=int((d.vertex< -1.e-5).sum()),
        inside=int((d.penetration_low>1.e-5).sum()),separated=int((d.gap_low>1.e-5).sum()),
        clear=int((d.penetration_high<=1.e-5).sum()),middle=d.margin.median(),
        minimum=d.margin.min(),maximum=d.margin.max(),q05=d.margin.quantile(.05),q95=d.margin.quantile(.95))
    for h in (5,15,35):
        r[f'fail_{h}']=int((d.penetration_low>h*.001).sum())
        r[f'safe_{h}']=int((d.penetration_high<=h*.001).sum())
    return r
def all_poses():
    MESH.mkdir(exist_ok=True,parents=True)
    summary=[];fields=[]
    for name,k in [('BV3',PINCH/'best.csv'),('BP7b',BPD/'status.csv.gz')]:
        x=pd.read_csv(k)
        if name=='BP7b':
            np.testing.assert_array_equal(x.event,np.arange(len(x)))
            q=pd.read_csv(BPD/'points.csv.gz')
            np.testing.assert_array_equal(x[['X','H','radius','pose']],q[['X','H','radius','pose']])
            assert sha(BPD/'points.csv.gz')==get(BPD/'tape.json')['points']
        r,qa=record(x)
        df=pd.concat([x,r],axis=1)
        rows=[stats(df,name)]
        if name=='BV3':
            for label,j in [('unique',df.drop_duplicates(['name','L','shape','pose','phi'])),
                ('one',df[df.share>=1]),('juvenile',df[df.share_335>=1])]:
                rows.append(stats(j,label))
            for k0,g in df.groupby('name'):rows.append(stats(g,k0))
        else:
            for label in ['strict','tight','primary','needs_both','guarded','stiff','lift','effective']:
                rows.append(stats(df[df[label]>0],label))
            for label,k0 in df.groupby(['effective','cell']):
                rows.append(stats(k0[k0.strict],str(label)))
        df.to_csv(MESH/(name+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
        pd.DataFrame(rows).to_csv(MESH/(name+'_summary.csv'),index=False)
        print(name,qa,flush=True)
        print(pd.DataFrame(rows[:9]).round(5).to_string(index=False),flush=True)
        summary.append(dict(name=name,**qa))
    put(MESH/'qa.json',summary)
if __name__=='__main__':all_poses()
