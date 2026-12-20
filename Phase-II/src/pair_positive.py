"""CN1. Positive upper brackets using the actual hard hand and continuous sweeps."""
from reach_pair import *
from steer_arm import sweep
from hold import upper
from arc_clearance import set_fixed
from functools import lru_cache
from time import perf_counter
# Decimal azimuth and tilt. The tiny reserve isolates static mathematical limits.
CASES=dict(
   different=((16,4),320,0,'1','1.025','189',60),
   torque=(20,'276.10969',0,'1','1.000001','189.762',60),
   friction=(20,'276.10969',0,'1.01810','1.000001','189',60),
   travel=(20,'274.9425',0,'1','1.000001','189','60.393'),
   field=('20.753','274.56',0,'1','1.000001','189',60),
   reallocate=(20,'277.15',-2,'1','1.0001','189',60),
   biased=(20,'276.10969',0,'1','1.025','190.831',60),
   split=(20,'278.14',-4,'1','1.025','189',60),
   planar=(20,320,-30,'1','1.025','189',60))
def enclose(task,d,q,i,kg):
    p=task;u=ball_axis(rad(d),rad(q))
    v=add(p.a,raw_point(points()[i]))
    b=v[1]-dot(v,u)*u[1]
    c=cross(u,v)[1]
    target=p.small if kg==40 else p.large
    w=target-p.o[1]-v[1]
    assert w>0 and b<0 and c>0
    H=c*c-(2*b+w)*w;assert H>0
    t=2*(w/(c+H.sqrt())).atan()
    assert 0<t<p.stop
    R=rot(u,t);T=rot(u,-t)
    D=add(p.o,R(v))
    assert D[1].overlaps(target) and D[1].rad()<val('1e-26')
    n=T(p.n)
    slack,hits=upper(points()-points()[i],n)
    assert hits==1 and slack.is_zero()
    # Velocity dotted with n is a single sine wave for every point.
    speed=[]
    for r in (p.n,n):
        h=cross(r,u)
        z=dot(p.a,h)-integer_hull(neg(h))
        assert z>0
        speed.append(z)
    k=val(kg)/80
    F=(A(0),k*p.y,k*p.z)
    pressure=dot(p.n,F)
    lateral=wh.norm(add(F,mul(-pressure,p.n)))
    friction=lateral/pressure
    assert 0<pressure<650 and friction<val(p.params['mu'])
    a,b,axes=wh.link_vectors(transfer=p.params['shift'])
    O=p.o;E=add(O,a);W=add(E,b)
    j0=(O,E,W);u0=(neg(u),axes[1],axes[2])
    tor=[]
    for j in range(3):
        r=R(add(add(O,v),neg(j0[j])))
        moment=cross(r,F)
        for x in range(j,3):
            moment=add(moment,mul(p.weight[x]*p.G,cross(R(add(p.com[x],neg(j0[j]))),Z)))
        if j==0:total=wh.norm(moment)
        tor.append(dot(moment,R(u0[j])))
    assert total<360 and abs(tor[0])<360 and abs(tor[1])<p.limit and abs(tor[2])<54
    slope,second=p.torque((i,),T(Y),T(Z))
    if kg==80:assert tor[1].overlaps(second)
    degree=t*180/A.pi()
    return dict(ax=[str(x) for x in u],support=i,n_points=len(points()),speed=[str(x) for x in speed],normal=str(pressure),
            hit=hits,t=str(degree),d=[str(x) for x in D],own_err='1e-8',torque=[str(x) for x in tor],magnitude=str(total),
            mu=str(friction),slope=str(slope),F=[str(x) for x in F],precision=wh.ctx.prec)
def body(name,kg):
    d,az,s,mu,extra,limit,travel=CASES[name]
    if type(d)==tuple:d=d[kg==80]
    i=13278 if az==320 else 13282
    p=Pair(angle=travel,shift=s,mu=mu,elbow=limit,squeeze=extra)
    result=enclose(p,d,az,i,kg)
    d=float(d);az=float(az)
    m=assess_c(d,az,kg,limit=float(travel),mu=float(mu),extra=float(extra),shift=s,vid=i,cert=True)
    angle=float(m['stop']);r=(3*kg/(4*np.pi*950*.49))**(1/3)
    assert abs(angle-float(A(result['t'])))<1.e-10 and abs(float(m['hull']))<1.e-12
    V,J,U,C,W=ref(s)
    a=turnvector(d,az);O=J[0]
    M=Rotation.from_rotvec(a*np.deg2rad(angle))
    axes=M.apply(U);axes[0]=-a
    v0=M.apply(V[2]-O)+O;D=v0[i]
    np.testing.assert_allclose(fl(tuple(A(x) for x in result['d'])),D,rtol=0.,atol=1.e-12)
    joints=M.apply(J-O)+O;centers=M.apply(C-O)+O
    n=fl(p.n);F=np.array([0.,float(p.y),float(p.z)])*kg/80.
    half=np.array([0.,D[1],-D[1]*.49*np.tan(np.deg2rad(2.))])
    centre=D-half
    np.testing.assert_allclose(np.linalg.norm(half/[.7,1.,.7]),r,rtol=0,atol=1e-13)
    np.testing.assert_allclose(n,sc.direction(-half/[.49,1.,.49]),rtol=0,atol=1e-13)
    tr=np.cross(axes,D-joints)
    grav=np.stack([np.sum(np.cross(centers[k:]-joints[k],EZ)*W[k:,None]*G0,axis=0) for k in range(3)])
    g=(axes*grav).sum(1)
    tor=tr@F+g
    cap=np.array([360.,float(limit),54.])
    np.testing.assert_allclose(tor,[float(m['t0']),float(m['t']),float(m['t2'])],atol=1e-10,rtol=0)
    for j,v in enumerate(result['torque']):assert A(v).contains(A(float(tor[j])))
    solver,forces=conic_effort(tr,g,cap,float(mu),650.,half,n,kg,True)
    pressure=F@n
    effort=max(pressure/650.,(abs(tor)/cap).max())
    assert solver['required']<=effort+1e-7 and effort<1.
    pair=np.stack([F,F*[1.,-1.,1.]])
    both=np.stack([half,half*[1.,-1.,1.]])
    equilibrium=max(abs(pair.sum(0)-kg*G0*EZ).max(),abs(np.cross(both,pair).sum(0)).max())
    assert equilibrium<1e-10
    # A clear supporting plane throughout the approach precludes target overlap.
    # For each other bone enclose the whole trajectory by a box in ellipsoid space.
    u=np.deg2rad(angle)
    def top(v,x):return float((projection(v-O,a,x,0.,u)+O@x).max())
    gap=[]
    for v in V[:2]:
        x,z,b=centre[0]-top(v,np.array([1.,0.,0.])),centre[2]-top(v,EZ),-centre[2]-top(v,-EZ)
        y=-top(v,EY);assert y>0
        sep=(np.linalg.norm([max(0.,x)/.7,y,max(0.,z,b)/.7])-r)*.7
        gap.append(float(sep))
    lateral=min(-top(v,EY) for v in V)
    anterior=min(-top(v,np.array([-1.,0.,0.])) for v in V)
    assert min(gap)>1e-4 and lateral>.10 and anterior>.52
    h=hull('narrow')
    throat=float((h[:,:3]@centre+h[:,3]-r*np.linalg.norm(h[:,:3]*[.7,1.,.7],axis=1)).max())
    assert throat>.04 and centre[0]-.7*r>1.2 and centre[0]+.7*r<3.65 and centre[2]-.7*r>-HIPS+.04 and centre[2]+.7*r<-.12
    test=inspect_object(pd.DataFrame([dict(x=centre[0],z=centre[2],b=r,shape='wide')]))
    axial=float(test.axis_clear[0])
    assert axial>1e-4
    max_own=max(float((W[k:]*np.linalg.norm(C[k:]-J[k],axis=1)).sum()*G0) for k in range(3))
    assert max_own<min(cap)
    edge=support_range(v0-D,n)
    assert edge[0]< -1. and edge[1]>1.
    meta=dict(name=name,kg=kg,delta=d,psi=az,shift=s,excursion=float(travel),cap=float(limit),mu=float(mu),margin=float(extra),
              vid=i,stop=angle,radius=r,x=centre[0],z=centre[2],fy=F[1],fz=F[2],friction=float(A(result['mu'])),
              shoulder=tor[0],resultant=float(m['norm']),elbow=tor[1],wrist=tor[2],pressure=pressure,effort=effort,
              price=solver['required'],shoulder_free=max_own,fore_clear=min(gap),min_y=lateral,axial=axial,torso=throat,
              force_residual=equilibrium,roll_min=edge[0],roll_max=edge[1])
    check=dict(ball=result,point=D.tolist(),solver=solver,solution=forces.tolist(),force=pair.tolist(),both=both.tolist(),
        lever=tr.tolist(),gravity=g.tolist(),arm_normals=n.tolist(),grip_gap=gap)
    return meta,check
def run():
    start=perf_counter();meta=[];reviews=[];sweeps={}
    D0.mkdir(parents=True,exist_ok=True)
    with Meter(.3) as log:
        for k in CASES:
            for kg in [40,80]:
                log.active=k
                x,j=body(k,kg)
                print(k,kg,x['stop'],x['elbow'],x['effort'],x['fore_clear'],flush=True)
                key=(x['delta'],x['psi'],x['shift'])
                sweeps[key]=max(x['stop']+1e-7,sweeps.get(key,0.))
                x['sweep']=list(sweeps).index(key)
                meta.append(x)
                reviews.append(dict(meta=x,**j))
        history=[]
        for (d,az,s),stop in sweeps.items():
            b=build_parcel(100,s);a=turnvector(d,az)
            fixed=set_fixed(b,SAFE)
            assert not any(fixed)
            group=[sweep(b,a,stop,0.,j,m) for j,m in product(range(3),[False,True])]
            tests=sum(len(v['trace']) for v in group)
            print('sweep',d,az,s,stop,tests,flush=True)
            history.append(dict(d=d,az=az,shift=s,stop=stop,internal=fixed,cells=tests,cover=group))
    dump(D0/'positive.csv',meta)
    put(D0/'positive.json',dict(reviews=reviews,history=history,device=log.stats(),seconds=perf_counter()-start))
if __name__=='__main__':run()