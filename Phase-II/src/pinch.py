"""BV3 procedural grasp grid with full six-axis equilibrium replay of winning poses."""
from lift import *
from reach import hull
from witness import certify_bank,tiered
from moments import cpu,gpu,ct,ptr
from device_log import Meter,sync,model,cp
import json
PINCH=LIFT/'pinch'
LARRAY=[.75,1.,1.25,1.5,2.]
PHASE=np.arange(-55.,70.01,2.5)
FRICTION=np.array([.5,1.,1.5,2.,1.])
HINGES=np.array([.7,1.,1.25,1.35,1.5,1.7,1.89])
TO=np.array([360.,189.,54.])
NC=len(FRICTION);PS=5+NC*8
G0=9.80665
HIPS=body.H0;MASS=body.M0
@lru_cache(maxsize=1)
def pose_table(name):
    # Reference grid. Re-evaluate all tip coordinates and normalized torque rows.
    theta,t=tiered(name)
    x,tb=certify_bank(name)
    q=x.copy()
    O,p,h,w,u,v,z,f=geom(name)
    A,B,C=[Rotation.from_rotvec(y[:,None]*k) for y,k in zip(theta.T,[u,v,z])]
    AB=A*B
    J=O+A.apply(p);K=J+AB.apply(h);D=K+(AB*C).apply(w)
    delta=np.stack([J-O,K-O,D-O],axis=1)
    assert np.max(abs(q[:,:9].reshape(-1,3,3)*[1,-1,-1]-delta))<5.e-13
    axes=np.stack([np.broadcast_to(u,D.shape),A.apply(v),AB.apply(z)],axis=1)
    piv=np.stack([np.broadcast_to(O,D.shape),J,K],axis=1)
    T=np.cross(axes,D[:,None,:]-piv)
    return np.ascontiguousarray(np.c_[delta.reshape(-1,9),q[:,9:12],(T[:,:,1:]/TO[None,:,None]).reshape(-1,6)]),theta
def data(name,L,shape,ix=None):
    a,c=map(float,SIZES[shape]);width=np.array([a,1.,c])
    O=geom(name)[0];q=pose_table(name)[0]
    if ix is not None:q=q[ix].copy()
    planes=hull(name).copy()
    mask=np.c_[planes[:,[0,2]],planes[:,3]-.04,np.linalg.norm(planes[:,:3]*width,axis=1)]
    z=np.deg2rad(PHASE);si=np.sin(z);co=np.cos(z)
    t=np.hypot(si,c*co)
    phi=np.c_[si,co,c*co/t,si/t]
    setup=np.r_[L,a,c,O,(4.*np.pi*950*a*c*G0/3.)]
    return tuple(np.ascontiguousarray(x,'f8') for x in (q,planes,mask,phi,setup,FRICTION))
@lru_cache
def launch(dev):
    hdr=f'#define PHI {len(PHASE)}\n#define NFACE {len(hull("basis"))}\n#define NCOEF {NC}\n#define PSIZE {PS}\n'
    txt=(ROOT/'src/types.h').read_text()+'\n'+hdr+(ROOT/'src/pinch.h').read_text()
    if dev:return gpu(txt,['pinch'])[0]
    f=cpu(txt).pinch;f.restype=None
    return f
def run(args,device,local=True):
    f=launch(device);n=len(args[0])
    if device:
        g=tuple(cp.asarray(x) for x in args)
        a=cp.empty((n,PS))
        f(((n+127)//128,),(128,),(*g,a,np.int32(n)))
        return a.get() if local else a
    a=np.zeros((n,PS))
    f(*(ptr(y) for y in args),ptr(a),ct.c_int(n))
    return a
def audit(name,L,shape,q,j,out,scoring=True):
    # Independent positions from each exact set of angles.
    a,c=map(float,SIZES[shape]);sides=np.array([a,1.,c])
    share,h,y,f=out
    row,theta=pose_table(name)
    ang=theta[q];phi=np.deg2rad(PHASE[int(h)])
    _,bones=pose(ang,L,name,True)
    assert bones['clear'][0]
    O=geom(name)[0];J,K,D=[bones[key][0] for key in ['J','K','D']]
    b=-D[1]/np.cos(phi)
    centre=D*np.array([1.,0.,1.])+np.array([0.,0.,c*b*np.sin(phi)])
    # The held object must be forward, clear below and below a horizontal neck screen.
    assert centre[2]-c*b> -HIPS+.04 and centre[2]+c*b<-.12 and centre[0]-a*b>1.20 and centre[0]+a*b<3.65
    planes=hull(name)
    def separate(I,Q,rad):
        test=lambda t:planes[:,:3]@t+planes[:,3]
        return np.max(np.minimum(test(I),test(Q)))-rad*np.sqrt(L)
    body_slack=[];obj_clear=[]
    for I,Q,ra,t in [(O,J,.062,1.),(J,K,.047,1.),(K,D,.044,.55)]:
        for sign in (1,-1):
            k=np.array([1,sign,1])
            body_slack.append(separate(I*k,Q*k,ra))
        e=(I-centre)/sides;g=(Q-I)/sides
        mid=I+(Q-I)*np.clip(-np.dot(e,g)/np.dot(g,g),0,t)
        obj_clear.append((np.linalg.norm((mid-centre)/sides)-b)*sides.min()-ra*np.sqrt(L))
    hull_slack=np.max(planes[:,:3]@centre+planes[:,3]-.04-b*np.linalg.norm(planes[:,:3]*sides,axis=1))
    assert hull_slack>0. and min(body_slack)>0. and min(obj_clear)>=-1.e-12
    half=D-centre
    assert abs(np.linalg.norm(half/sides)-b)<1.e-12
    mass=b**3*(4*np.pi/3)*950*a*c
    n=sc.direction(-half/sides**2)
    assert n[1]>=.4 and np.dot(n,D-K)>=-.2*np.linalg.norm(D-K)-1.e-10
    mu=FRICTION[j]
    cap=650.*(bones['margin'][0] if j==NC-1 else 1.)
    force=np.array([0.,y*f,f]);mirror=np.array([1.,-1.,1.])
    normal=np.dot(n,force)
    error=(np.linalg.norm(force-normal*n)-mu*normal)/cap
    assert error<1.e-8 and normal>0. and normal<cap+1.e-7
    axes=geom(name)[4:7]
    a1,a2,a3=[Rotation.from_rotvec(k*w) for k,w in zip(axes,ang)]
    ax=np.stack([axes[0],a1.apply(axes[1]),(a1*a2).apply(axes[2])])
    tr=np.cross(ax,D-np.stack([O,J,K]))
    tor=tr@force
    assert np.max(abs(tor)/TO/L)<1.00000001
    clear=force+force*mirror-np.array([0.,0.,mass*G0*share])
    moment=np.cross(half,force)+np.cross(half*mirror,force*mirror)
    residual=max(np.max(abs(clear)),np.max(abs(moment)))
    assert residual<1.e-7
    if scoring:
        G=sc.basis(np.stack([half,half*mirror]),np.stack([n,n*mirror]))
        k=np.zeros((6,6));k[:3,:3]=tr@G[:3,:3];k[3:,3:]=(tr*mirror)@G[:3,3:]
        limits=np.vstack([k,-k]),np.tile(TO*L/cap,4)
        check=sc.solve(G,mu,np.ones(2),-sc.DIRECTION['rise'],limits=limits)
        residual_socp=max(abs(check[:2]-f*2./cap))
        assert check[6:].sum()>0 and max(check[2:5])<1.e-6 and residual_socp<1.e-6,(q,j,check,share,residual_socp)
    else:residual_socp=None
    return dict(phi=PHASE[int(h)],x=centre[0],z=centre[2],b=b,kg=mass,ratio=mass/MASS,
        kg_335=335*mass/MASS,margin_body=min(body_slack),margin_links=min(obj_clear),margin_torso=hull_slack,
        mu=mu,discount=int(j==NC-1),share=share,share_335=share*(MASS/335.)**(1/3),N=cap,squeeze=force[1],support=f,
        theta1=np.rad2deg(ang[0]),theta2=np.rad2deg(ang[1]),theta3=np.rad2deg(ang[2]),tor1=tor[0],tor2=tor[1],tor3=tor[2],
        residual=residual,cone_error=residual_socp)
def test():
    rng=np.random.default_rng(443959)
    captures=[];summary=[]
    for name,L in [('basis',1.),('basis',1.5),('shift',1.25),('inner',.75)]:
        for shape in SIZES:
            ix=rng.integers(0,len(pose_table(name)[0]),size=4096)
            a=data(name,L,shape,ix)
            cpu0=run(a,False);gpu0=run(a,True)
            assert np.array_equal(cpu0[:,:5],gpu0[:,:5])
            np.testing.assert_allclose(cpu0,gpu0,rtol=1.e-10,atol=1.e-10)
            for j in range(NC):
                vals=cpu0[:,5+4*j:9+4*j];k=np.argmax(vals[:,0])
                if vals[k,0]>0.:
                    captures.append(dict(name=name,L=L,shape=shape,pose=ix[k])|audit(name,L,shape,ix[k],j,vals[k]))
            h=dict(name=name,L=L,shape=shape,exposure=len(ix),err=np.max(abs(cpu0-gpu0)),
                  valid=int(cpu0[:,3].sum()),maximum=float(cpu0[:,9].max()))
            summary.append(h)
            print(h,flush=True)
    PINCH.mkdir(exist_ok=True,parents=True)
    if captures:dump(PINCH/'pilot.csv',captures)
    dump(PINCH/'cpu.csv',summary)
if __name__=='__main__':test()
