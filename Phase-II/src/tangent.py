"""BV4B. A hand is a rigid set with two claws. Preserve the surface extremum."""
from pinch import *
from pinch_panel import excursion
import arm_surface as arm
import mesh_margin as mesh
from traits_io import T as TRAITS
TANGENT=OUTBV/'tangent'
CF=FRICTION[:4].copy()
NC4=len(CF)
TS=9+4*NC4*3*2+30
@lru_cache()
def hand():
    O,p,q=geom()[:3]
    with np.load(TRAITS/'limb_support.npz') as f:
        v=f['RightHand'];idx=f['RightHand_id'];dig=f['RightHand_claw']
    return np.ascontiguousarray(np.c_[v-(O+p+q),dig]),idx
@lru_cache(maxsize=1)
def geometry(name):
    theta,t=tiered(name)
    O,p,q,d,u,v,w,f=geom(name)
    A,B,C=[Rotation.from_rotvec(y[:,None]*k) for y,k in zip(theta.T,[u,v,w])]
    AB=A*B
    J=A.apply(p);K=J+AB.apply(q)
    r=(AB*C).as_matrix()
    out=np.ascontiguousarray(np.c_[J,K,r.reshape(-1,9),np.broadcast_to(u,K.shape),A.apply(v),AB.apply(w)])
    return out,theta
@lru_cache
def tangent_launcher(device):
    hdr=(f'#define PHI {len(PHASE)}\n#define NFACE {len(hull("basis"))}\n#define NCOEF {NC4}\n'
       f'#define REF335 {(335./MASS)**(1/3):.17g}\n#define TSIZE {TS}\n#define NV {len(hand()[0])}\n#define IZERO {list(PHASE).index(0.)}\n')
    txt=(ROOT/'src/types.h').read_text()+'\n'+hdr+(ROOT/'src/pinch.h').read_text().split('ENTRY void pinch')[0]+'\n'+(ROOT/'src/tangent.h').read_text()
    if device:return gpu(txt,['supportid','tangent'])
    lib=cpu(txt)
    fn=[lib.supportid,lib.tangent]
    for f in fn:f.restype=None
    return fn
def fields(name,L,shape,ix=None):
    a,c=map(float,SIZES[shape]);width=np.array([a,1.,c])
    O=geom(name)[0];q=geometry(name)[0]
    if ix is not None:q=q[ix].copy()
    planes=hull(name).copy()
    mask=np.c_[planes[:,[0,2]],planes[:,3]-.04,np.linalg.norm(planes[:,:3]*width,axis=1)]
    z=np.deg2rad(PHASE);si=np.sin(z);co=np.cos(z)
    t=np.hypot(si,c*co)
    phi=np.c_[si,co,c*co/t,si/t]
    setup=np.r_[L,a,c,O,(4.*np.pi*950*a*c*G0/3.)]
    return tuple(np.ascontiguousarray(x,'f8') for x in (q,planes,mask,phi,setup,CF,hand()[0]))
def support(f,dev=True):
    launch=tangent_launcher(dev)[0]
    args=(f[0],f[3],f[6])
    shape=(len(f[0]),len(PHASE))
    if dev:
        v=cp.empty(shape,'i4')
        g,proj,h=(cp.asarray(x) for x in args)
        for j in range(0,len(g),16384):
            n=min(len(g)-j,16384)*shape[1]
            launch(((n+127)//128,),(128,),(g[j:],proj,h,v[j:],np.int32(n)))
        return v.get()
    v=np.zeros(shape,'i4')
    launch(*(ptr(y) for y in args),ptr(v),ct.c_int(v.size))
    return v
def eval_tangent(f,idx,dev=True):
    launch=tangent_launcher(dev)[1]
    args=f+(idx,)
    shape=(len(f[0]),TS)
    if dev:
        v=cp.empty(shape,'f8')
        g=tuple(cp.asarray(x) for x in args)
        launch(((len(v)+127)//128,),(128,),(*g,v,np.int32(len(v))))
        return v.get()
    v=np.zeros(shape,'f8')
    launch(*(ptr(y) for y in args),ptr(v),ct.c_int(len(v)))
    return v
def site_audit(name,L,shape,row,j,out,vid,digit):
    a,c=map(float,SIZES[shape]);sides=np.array([a,1.,c])
    share,h,y,f=out
    ang=geometry(name)[1][row];phi=np.deg2rad(PHASE[int(h)])
    O,p,q,_,u,v,w,_=geom(name)
    h1,h2,h3=[Rotation.from_rotvec(k*t) for k,t in zip([u,v,w],ang)]
    J=O+L*h1.apply(p);K=J+L*h1.apply(h2.apply(q))
    raw,ix=hand()
    assert int(raw[vid,3])==digit
    D=K+L*h1.apply(h2.apply(h3.apply(raw[vid,:3])))
    b=-D[1]/np.cos(phi)
    centre=D*np.array([1.,0.,1.])+np.array([0.,0.,c*b*np.sin(phi)])
    assert centre[2]-c*b> -HIPS+.04 and centre[2]+c*b<-.12 and centre[0]-a*b>1.20 and centre[0]+a*b<3.65
    planes=hull(name)
    def separate(I,Q,rad):
        test=lambda t:planes[:,:3]@t+planes[:,3]
        return np.max(np.minimum(test(I),test(Q)))-rad*np.sqrt(L)
    body_slack=[];obj_clear=[]
    for I,Q,ra in [(O,J,.062),(J,K,.047),(K,D,.022)]:
        for sign in (1,-1):
            k=np.array([1,sign,1])
            body_slack.append(separate(I*k,Q*k,ra))
        if ra==.022:continue
        e=(I-centre)/sides;g=(Q-I)/sides
        mid=I+(Q-I)*np.clip(-np.dot(e,g)/np.dot(g,g),0,1)
        obj_clear.append((np.linalg.norm((mid-centre)/sides)-b)*sides.min()-ra*np.sqrt(L))
    hull_slack=np.max(planes[:,:3]@centre+planes[:,3]-.04-b*np.linalg.norm(planes[:,:3]*sides,axis=1))
    assert hull_slack>0. and min(body_slack)>0. and min(obj_clear)>=-1.e-12
    half=D-centre
    assert abs(np.linalg.norm(half/sides)-b)<1.e-12
    mass=b**3*(4*np.pi/3)*950*a*c
    inward=sc.direction(-half/sides**2)
    assert inward[1]>=.4 and np.dot(inward,D-K)>=-.2*np.linalg.norm(D-K)-1.e-10
    v0,_,c0,groups=arm.bones()[2]
    H=K+L*(h1*h2*h3).apply(v0-(O+p+q))
    assert np.linalg.norm(D-H[ix[vid]])<1.e-12
    tangent=((H-D)@inward).max()
    assert abs(tangent)<1.e-12 and H[:,1].max()<-.002+1.e-12
    mu=CF[j];cap=650.
    normal=inward
    force=np.array([0.,y*f,f]);mirror=np.array([1.,-1.,1.])
    reaction=np.dot(normal,force)
    error=(np.linalg.norm(force-reaction*normal)-mu*reaction)/cap
    assert error<1.e-8 and reaction>0. and reaction<cap+1.e-7
    ax=np.stack([u,h1.apply(v),(h1*h2).apply(w)])
    tr=np.cross(ax,D-np.stack([O,J,K]))
    tor=tr@force
    assert np.max(abs(tor)/TO/L)<1.00000001
    clear=force+force*mirror-np.array([0.,0.,mass*G0*share])
    moment=np.cross(half,force)+np.cross(half*mirror,force*mirror)
    residual=max(np.max(abs(clear)),np.max(abs(moment)))
    assert residual<1.e-7
    G=sc.basis(np.stack([half,half*mirror]),np.stack([normal,normal*mirror]))
    k=np.zeros((6,6));k[:3,:3]=tr@G[:3,:3];k[3:,3:]=(tr*mirror)@G[:3,3:]
    limits=np.vstack([k,-k]),np.tile(TO*L/cap,4)
    check=sc.solve(G,mu,np.ones(2),-sc.DIRECTION['rise'],limits=limits)
    residual_socp=max(abs(check[:2]-f*2./cap))
    assert check[6:].sum()>0 and max(check[2:5])<1.e-6 and residual_socp<1.e-6,(row,j,check,share,residual_socp)
    return dict(phi=PHASE[int(h)],x=centre[0],z=centre[2],b=b,kg=mass,ratio=mass/MASS,vid=vid,vertex=int(ix[vid]),
        point_x=D[0],point_y=D[1],point_z=D[2],side=-H[:,1].max(),group=groups[c0[ix[vid]]],
        kg_335=335*mass/MASS,margin_body=min(body_slack),margin_links=min(obj_clear),margin_torso=hull_slack,
        mu=mu,share=share,share_335=share*(MASS/335.)**(1/3),N=cap,squeeze=force[1],support=f,
        theta1=np.rad2deg(ang[0]),theta2=np.rad2deg(ang[1]),theta3=np.rad2deg(ang[2]),tor1=tor[0],tor2=tor[1],tor3=tor[2],
        residual=residual,cone_error=residual_socp,tangency=tangent)
def run_test():
    rng=np.random.default_rng(399438)
    rows=[];summary=[]
    for name,L in [('basis',1.),('shift',1.5)]:
        for shape in SIZES:
            ix=rng.integers(0,len(geometry(name)[0]),size=1024)
            f=fields(name,L,shape,ix)
            a=support(f,False);d=support(f,True)
            np.testing.assert_array_equal(a,d)
            u=eval_tangent(f,a,False);v=eval_tangent(f,d,True)
            np.testing.assert_array_equal(u[:,:9],v[:,:9])
            np.testing.assert_allclose(u,v,rtol=1.e-10,atol=1.e-10)
            for digit in range(3):
                k=9+(1+2*digit*NC4)*4
                best=int(u[:,k].argmax())
                if u[best,k]==0.:continue
                q=site_audit(name,L,shape,ix[best],1,u[best,k:k+4],a[best,int(u[best,k+1])],digit)
                rows.append(dict(name=name,L=L,shape=shape,pose=ix[best],digit=digit)|q)
            s=dict(name=name,L=L,shape=shape,n=len(ix),support=a.size,max_error=float(abs(u-v).max()),
                contact=int(u[:,3:6].sum()),claw=int(u[:,4:6].sum()))
            print(s,flush=True);summary.append(s)
    TANGENT.mkdir(exist_ok=True,parents=True)
    dump(TANGENT/'check.csv',summary)
    if rows:
        w=pd.DataFrame(rows)
        w.to_csv(TANGENT/'pilot.csv',index=False)
        print(w[['name','L','shape','group','pose','phi','kg','share']].round(4).to_string())
if __name__=='__main__':run_test()