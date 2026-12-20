"""BW4b. Presented ellipsoid, reach, load, then pitch about two material contacts."""
from arc_clearance import PATH,EXAMPLES
from matched_score import *
import whole_hand as wh
from scipy.integrate import solve_ivp
from scipy.special import ellipk,ellipj
from scipy.optimize import brentq
from skeletal_panel import inspect_object
VID=13278
TIP=796
EY=np.array([0.,1.,0.]);EZ=np.array([0.,0.,1.])
def upper(d,r):
    pos=np.maximum(d,0);neg=np.minimum(d,0)
    u=np.array([int((v*wh.U1).upper().ceil().unique_fmpz()) for v in r],'i8')
    l=np.array([int((v*wh.U1).lower().floor().unique_fmpz()) for v in r],'i8')
    assert int(max(abs(u).max(),abs(l).max()))*6*int(abs(d).max())<2**62
    slack=pos@u+neg@l
    return wh.A(int(slack.max()))/(wh.U0*wh.U1),int((slack==0).sum())
def certify(step,kg,stop,sign):
    # All coordinates computed from the textual decimal input, not FP64.
    p,q,U=wh.link_vectors(transfer=step)
    _,delta,O,known=wh.coordinate()
    u=U[0];t=wh.rad(stop)
    B=wh.add(wh.add(p,q),wh.mul(-1,delta))
    data=wh.raw_integer('RightHand')
    arm_pt=wh.add(B,wh.raw_point(data[VID]-known))
    D=wh.add(O,wh.rot(u,-t)(arm_pt))
    rad=wh.radius(int(kg));co=-D[1]/rad
    si=sign*(1-co*co).sqrt()
    n=(wh.A(0),wh.val('.7')*co,si)
    n=wh.mul(1/wh.norm(n),n)
    r=wh.rot(u,t)(n)
    gap,hits=upper(data-data[VID],r)
    assert hits==1 and gap.is_zero()
    speed=[]
    for theta in (wh.A(0),t):
        a=wh.rot(u,theta)(n)
        g=wh.cross(a,wh.mul(-1,u))
        d=wh.dot(B,g)-wh.integer_hull(wh.mul(-1,g))
        assert d>0
        speed.append(str(d))
    # Every vertex's signed approach speed is A cos(t)+B sin(t).
    # Interpolation uses positive sine weights with sum >=1 on [0,T], T<pi.
    return dict(terminal=[str(x) for x in D],radius=str(rad),approach_speed=speed,co=str(co),si=str(si),
        material_axis_offset=str(rad*wh.val('.7')*si),tight=hits,points=len(data),bound=str(gap),precision=wh.ctx.prec)
def peak(a,b,c,lo,hi):
    # max of a cos(t)+b sin(t)+c over a closed interval of width <=2 pi.
    phase=(np.arctan2(b,a)-lo)%(2*np.pi)+lo
    assert 0.<=hi-lo<=2*np.pi
    m=list(a*np.cos(t)+b*np.sin(t) for t in (lo,hi))
    return np.where(phase<=hi,np.hypot(a,b),np.maximum(*m))+c
def projection(V,axis,n,lo,hi):
    c=(V@axis)*(axis@n)
    return peak(V@n-c,np.cross(axis,V)@n,c,lo,hi)
def position(b,t):
    T,J,U,C=forward(b,np.array([[-t,0.,0.]]))
    verts=[b.bone(j,arr[0])@f[:,:3].T+f[:,3] for j,(arr,f) in enumerate(zip(arm.bones(),T[0]))]
    return verts,J[0],U[0],C[0]
def check_arc(b,t,r,n,D):
    O=geom()[0];u=-geom()[4];V,J,U,C=position(b,0.)
    y=[-(projection(v-O,u,EY,0.,t)+O[1]).max() for v in V]
    x=[-(projection(v-O,u,[-1.,0.,0.],0.,t)-O[0]).max() for v in V]
    assert min(y[:2])>r+1.e-5 and min(y)>.10 and min(x)>.52
    w=condition(b)[4:]
    arms=np.stack([np.sum(np.cross(U[j],C[j:]-J[j])*w[j:,None],axis=0) for j in range(3)])
    grav=G0*np.maximum(projection(arms,u,EZ,0.,t),projection(arms,u,-EZ,0.,t))
    assert (grav<TO).all()
    guard=float(np.min((D-V[2])@n))
    assert guard>0.
    return dict(y_min=y,x_min=x,self_weight_bound=grav.tolist(),initial_separation=guard)
def support_range(W,n):
    # Upper bound for hands in hard-point contact. A failed inequality does not suffice to show penetration.
    a=W[:,2]*n[2];b=W[:,0]*n[2];c=W[:,1]*n[1]
    def before(t,side):
        v=peak(a,side*b,c,0.,t)
        return float(v.max())
    assert before(0.,1)<1.e-11
    def side(s):
        l=0.;h=np.pi
        for _ in range(60):
            k=(l+h)*.5
            if before(k,s)>1.e-13:h=k
            else:l=k
        return np.rad2deg(l)
    return -side(-1),side(1)
def scene(step,kg,stop,squeeze,sign):
    b=Shift(step=step)
    t=np.deg2rad(stop)
    V,J,U,C=position(b,t)
    D=V[2][VID];r=(kg/(4*np.pi*950*.49/3.))**(1/3)
    si=sign*np.sqrt(1.-(D[1]/r)**2)
    meta,(tr,gr,half,n)=piece(np.array([-t,0.,0.]),b,'wide',kg,TIP,TIP,0.,si)
    assert meta['vertex']==VID
    cr=certify(step,kg,stop,sign)
    arc=check_arc(b,t,r,n,D)
    s=condition(b);w=gr@s[4:]
    way,load=conic_effort(tr,w,TO,1.,650.,half,n,kg,True)
    f=np.array([0.,squeeze,kg*G0/2]);ft=f@n
    tau=tr@f+w
    ratio=np.linalg.norm(f-ft*n)/ft
    assert ratio<1. and ft<650. and np.all(abs(tau)<TO)
    assert abs(half[0])<1.e-12
    # Reactions onto the object, after cancelling the stand. Wrench rank five.
    G=sc.basis(np.stack([half,half*[1.,-1.,1.]]),np.stack([n,n*[1.,-1.,1.]]))
    spec=np.linalg.svd(G,compute_uv=False)
    assert spec[4]>1.e-4 and spec[-1]<1.e-10
    axial=inspect_object(pd.DataFrame([dict(x=meta['x'],z=meta['z'],b=r,shape='wide')]))
    edge=support_range(V[2]-D,n)
    d=-half[2];I=kg*(.4*(.7*r)**2+d**2)
    assert axial.axis_clear[0]>2.*abs(d)
    a=meta|dict(step=step,squeeze=squeeze,sign=sign,point_rank=int(np.linalg.matrix_rank(G)),sv=spec.tolist(),
        radius=r,normal=n.tolist(),pressure=ft,mu_required=ratio,torque=tau.tolist(),gravity=w.tolist(),torque_use=max(abs(tau)/TO),
        offset=d,inertia=I,stiffness=-kg*G0*d,effort=way,optimal_force=load.tolist(),above_min=edge[0],above_max=edge[1],
        arm_mass=s[4:].tolist(),axial_clear=axial.axis_clear[0],other=arc,ball=cr)
    return a,(n,w,tr)
if __name__=='__main__':
    for e in EXAMPLES:
        for sign in [-1,1]:
            a,q=scene(*e,sign)
            print({k:a[k] for k in ('step','sign','above_min','above_max','offset','stiffness','axial_clear','other','ball')})
