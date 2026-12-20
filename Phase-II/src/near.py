"""BW5c. Explicit paths near the hard-mesh exclusion boundary.
Stage 1 wrist only. Stage 2 shoulder only. Stage 3 transfer weight at rest.
"""
from hold import *
from arc_clearance import obstructed,relative,SAFE
from aperture import AP
from hold_score import oscillator
import math
CLOSE=[(37.27,60.,60.,325.),(10.94,80.,60.,422.)]
WRIST=4.08
def proof(d,kg,stop):
    p,q,U=wh.link_vectors(transfer=d)
    _,delta,O,known=wh.coordinate()
    S=wh.rad(stop);W=wh.rad(WRIST)
    X=wh.raw_integer('RightHand')
    A=wh.add(p,q)
    tcp=wh.add(wh.raw_point(X[VID]-known),wh.mul(-1,delta))
    D=wh.add(O,wh.rot(U[0],-S)(wh.add(A,wh.rot(U[2],W)(tcp))))
    b=wh.radius(int(kg));co=-D[1]/b;si=-(1-co*co).sqrt()
    n=(wh.A(0),wh.val('.7')*co,si)
    n=wh.mul(1/wh.norm(n),n)
    v=wh.rot(U[2],-W)(wh.rot(U[0],S)(n))
    gap,hits=upper(X-X[VID],v)
    assert hits==1 and gap.is_zero()
    speed=[]
    for theta in (wh.A(0),S):
        g=wh.cross(wh.rot(U[0],theta)(n),wh.mul(-1,U[0]))
        r=wh.rot(U[2],-W)(g)
        floor=wh.dot(A,g)-wh.dot(r,delta)-wh.integer_hull(wh.mul(-1,r))
        assert floor>0
        speed.append(str(floor))
    return dict(D=[str(x) for x in D],co=str(co),si=str(si),offset=str(wh.val('.7')*b*si),
        support=str(gap),hits=hits,points=len(X),speed=speed,precision=wh.ctx.prec)
def angle(s,w):
    x,y=np.broadcast_arrays(np.atleast_1d(s),np.atleast_1d(w))
    return np.deg2rad(np.c_[-x,x*0.,y])
def pose(b,s,w):
    T,J,U,C=forward(b,angle(s,w))
    v=[b.bone(i,pts[0])@f[:,:3].T+f[:,3] for i,(pts,f) in enumerate(zip(arm.bones(),T[0]))]
    return v,J[0],U[0],C[0]
def cover(b,stop,part,other,mirror=False,margin=SAFE):
    # During the initial wrist swing the upper arm and forearm stay fixed.
    # During the shoulder swing there are no relative motions within a limb.
    wrist=other!='body'
    V,J,U,C=pose(b,0.,0. if wrist else WRIST)
    center=J[2 if wrist else 0]
    axis0=U[2] if wrist else -U[0]
    turn=WRIST if wrist else stop
    reach=np.linalg.norm(np.cross(V[part]-center,axis0),axis=1).max()+1.e-6
    leaf=tissue(part,b)
    fixed=axis() if other in ('body','base') else tissue(other,b)
    depth=4;active=np.arange(16)
    log=[];samples=0
    while len(active):
        h=1<<depth
        mid=turn*(active+.5)/h
        T=forward(b,angle(0.,mid) if wrist else angle(mid,WRIST))[0]
        frame=T[:,part].copy()
        if mirror:frame[:,1]*=-1.
        if other not in ('body','base'):frame=relative(frame,T[:,other])
        rad=margin+reach*.5*np.deg2rad(turn)/h
        fail=obstructed(leaf,fixed,frame,np.full(len(frame),rad))
        ix=np.unique(np.linspace(0,len(frame)-1,3,dtype=int))
        ck=obstructed(leaf,fixed,frame[ix],np.full(len(ix),rad),False)
        np.testing.assert_array_equal(ck,fail[ix]);samples+=len(ix)
        log.extend(dict(level=depth,cell=int(i),pad=rad,pairs=int(v)) for i,v in zip(active,fail))
        bad=active[fail>0]
        active=(bad[:,None]*2+np.array([0,1])).ravel()
        if depth>24 or len(active)>1500:raise ArithmeticError((b,part,other,mirror,depth,len(active)))
        depth+=1
    assert sum(2.**(-r['level']) for r in log if r['pairs']==0)==1.
    return dict(part=part,against=other,mirror=mirror,arc=turn,reach=reach,guard=margin,decisions=log,
         tests=len(log),max_depth=depth-1,cpu=samples,faces=len(leaf.v))
def verify_scene(d,kg,stop,squeeze):
    b=Shift(step=d)
    ball=proof(d,kg,stop)
    V,J,U,C=pose(b,stop,WRIST)
    D=V[2][VID];r=(kg/(4*np.pi*950*.49/3.))**(1/3)
    assert np.max(abs(D-[float(wh.A(x).mid()) for x in ball['D']]))<1.e-13
    si=-np.sqrt(1.-(D[1]/r)**2)
    meta,(tr,gr,half,n)=piece(angle(stop,WRIST)[0],b,'wide',kg,TIP,TIP,0.,si)
    s=condition(b);w=gr@s[4:]
    way,load=conic_effort(tr,w,TO,1.,650.,half,n,kg,True)
    f=np.array([0.,squeeze,kg*G0/2]);ft=f@n
    tau=tr@f+w
    ratio=np.linalg.norm(f-ft*n)/ft
    assert ratio<1. and ft<650. and np.all(abs(tau)<TO)
    # Wrist stage, entire hand moves by at most its arc length.
    A,K,Z,H=pose(b,0.,0.)
    displacement=np.linalg.norm(A[2]-K[2],axis=1).max()*np.deg2rad(WRIST)
    wrist_distance=-A[2][:,1].max()-displacement
    assert wrist_distance>r+.10 and A[2][:,0].min()-displacement>.52
    # Tighter-than-needed uniform moment bound for wrist and shoulder stages:
    # each segment COM stays within the sum of lengths plus the spacer.
    length=np.linalg.norm(geom()[1:3],axis=1)@b.lengths[:2]+np.linalg.norm(b.delta)+np.linalg.norm(C[2]-J[2])
    for j in range(2):
        for k in range(j,2):
            assert np.linalg.norm(C[k]-J[j])<length
    gravity=length*G0*s[4:].sum()
    assert gravity<TO.min()
    B,K,Z,H=pose(b,0.,WRIST)
    y=[-(projection(v-K[0],-Z[0],EY,0.,np.deg2rad(stop))+K[0,1]).max() for v in B]
    x=[-(projection(v-K[0],-Z[0],[-1.,0.,0.],0.,np.deg2rad(stop))-K[0,0]).max() for v in B]
    assert min(y[:2])>r+1.e-5 and min(y)>.10 and min(x)>.52
    edge=support_range(V[2]-D,n)
    off=-half[2];I=kg*(.4*(.7*r)**2+off**2)
    axial=inspect_object(pd.DataFrame([dict(x=meta['x'],z=meta['z'],b=r,shape='wide')]))
    assert axial.axis_clear[0]>2*abs(off)
    a=meta|dict(step=d,squeeze=squeeze,sign=-1,normal=n.tolist(),pressure=ft,mu_required=ratio,torque=tau.tolist(),
        gravity=w.tolist(),torque_use=max(abs(tau)/TO),offset=off,inertia=I,stiffness=-kg*G0*off,
        effort=way,optimal_force=load.tolist(),above_min=edge[0],above_max=edge[1],
        arm_mass=s[4:].tolist(),axial_clear=axial.axis_clear[0],ball=ball,wrist_position_bound=wrist_distance,
        limits=dict(x_min=x,y_min=y,self_weight=gravity))
    y0=[oscillator(a,(n,w,tr),side)[0] for side in (-1,1)]
    for item in y0:item['restoring']=bool(item['restoring'])
    a['pitch']=y0
    return a
def run():
    t=perf_counter()
    with Meter(.4) as tracker:
        all0=[]
        for row in CLOSE:
            b=Shift(step=row[0]);stop=row[2]
            a=verify_scene(*row)
            print(a['step'],a['mu_required'],a['torque_use'],a['offset'],a['above_max'],flush=True)
            tracker.active=str(b.step)
            # Upper vs forearm relative transform is fixed at all times.
            T=forward(b,angle(0.,0.))[0]
            pad=obstructed(tissue(1,b),tissue(0,b),relative(T[:,1],T[:,0]),np.array([SAFE]),False)
            assert pad[0]==0
            tests=[]
            for item in [(2,0,False),(2,1,False),(2,'base',False),(2,'base',True)]+[(j,'body',m) for j,m in product(range(3),[False,True])]:
                r=cover(b,stop,*item);tests.append(r)
                print(row[0],item,r['tests'],r['max_depth'],round(perf_counter()-t,2),flush=True)
            a['sweep']=tests
            all0.append(a)
    put(AP/'near.json',dict(rows=all0,seconds=perf_counter()-t,stats=tracker.stats()))
if __name__=='__main__':run()
