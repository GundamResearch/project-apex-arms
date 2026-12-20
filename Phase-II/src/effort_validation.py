"""BV5D. Reconstruct every selected equilibrium as a 6-D contact cone problem."""
from effort_panel import *
from skeletal_panel import inspect_object
import clarabel
from scipy.sparse import csc_matrix
from functools import lru_cache
MIRROR=np.array([1.,-1.,1.])
def conic_effort(lever,weight,limit,mu,normal_cap,half,inward,mass,want_force=False):
    # Both hands are free to choose a normal and two tangential components.
    # z is the required effort. All forces scaled by the nominal force cap.
    # G times the six coefficients gives the complete wrench on the ellipsoid.
    G=sc.basis(np.stack([half,half*MIRROR]),np.stack([inward,inward*MIRROR]))
    K=np.zeros((6,6));K[:3,:3]=lever@G[:3,:3];K[3:,3:]=(lever*MIRROR)@G[:3,3:]
    ratios=np.tile(weight/limit,2);K*=normal_cap/np.tile(limit,2)[:,None]
    C=np.zeros((33,7));b=np.zeros(33);target=np.zeros(7);target[6]=1.
    C[:6,:6]=G;b[2]=mass*G0/normal_cap
    C[6,0]=1.;C[7,3]=1.
    C[6:21,-1]=-1.
    C[8:14,:6]=K;C[14:20,:6]=-K;b[8:14]=-ratios;b[14:20]=ratios
    # Lower bound from carrying one's own arm when the object is absent.
    b[20]=-max(abs(ratios))
    C[21:27,:6]=-np.diag([mu,1.,1.]*2)
    cones=[clarabel.ZeroConeT(6),clarabel.NonnegativeConeT(15),clarabel.SecondOrderConeT(3),clarabel.SecondOrderConeT(3)]
    C=C[:27];b=b[:27]
    def fit(e):
        solver=clarabel.DefaultSolver(csc_matrix((7,7)),target,csc_matrix(C),b,cones,sc.parameters(e))
        sol=solver.solve();x=np.array(sol.x);z=np.array(sol.z)
        u=C@x-b;v=u[21:].reshape(2,3)
        g=z[21:].reshape(2,3)
        dual_cone=max(-np.min(z[6:21]),np.max(np.linalg.norm(g[:,1:],axis=1)-g[:,0]))
        dual=max(dual_cone,np.max(abs(C.T@z+target)))
        primal=max(abs(u[:6]).max(),np.max(u[6:21]),np.max(v[:,0]+np.linalg.norm(v[:,1:],axis=1)))
        gap=abs(x[-1]+b@z)/max(1.,abs(x[-1]))
        ret=dict(required=x[-1],solver_primal=primal,solver_dual=dual,solver_gap=gap,
                 solved=str(sol.status),iterations=sol.iterations)
        return ret,x
    ret,x=fit(1.e-10)
    def error(d):return max(d['solver_primal'],d['solver_dual'],d['solver_gap'])
    if error(ret)>2.e-7 or ret['solved'] not in ('Solved','AlmostSolved'):
        v,y=fit(2.e-9)
        if error(v)<error(ret):ret,x=v,y
    assert ret['solved'] in ('Solved','AlmostSolved') and error(ret)<2.e-6,(ret,x)
    forces=(np.stack([G[:3,:3]@x[:3],G[:3,3:]@x[3:6]])*normal_cap)
    if want_force:return ret,forces
    return ret
def exact_point(b,ang,shape,phi,vid):
    O,p,q,d,u,v,w,t=geom()
    # Independent composition from rotation matrices on arbitrary input points.
    r0,r1,r2=[Rotation.from_rotvec(h*s).as_matrix() for h,s in zip(ang,[u,v,w])]
    r01=r0@r1;r012=r01@r2
    l0,l1,_=b.lengths
    h=O+p;q0=h+q
    J=O+r0@(l0*p);K=J+r01@(l1*q+b.delta)
    P=np.array([O,J,K])
    dirs=np.stack([u,r0@v,r01@w])
    idx=hand()[1][vid]
    verts,_,cl,parts=arm.bones()[2]
    label=parts[cl[idx]]
    assert 'claw' in label
    D=K+r012@(verts[idx]-q0)
    a,c=map(float,SIZES[shape]);ratio=np.array([a,1.,c])
    rad=-D[1]/np.cos(phi)
    centre=np.array([D[0],0.,D[2]+c*rad*np.sin(phi)])
    half=D-centre
    inward=sc.direction(-half/ratio**2)
    m=4*np.pi*950*a*c*rad**3/3
    assert abs(np.linalg.norm(half/ratio)-rad)<1.e-12
    assert abs(np.max((verts-verts[idx])@(r012.T@inward)))<1.e-12
    assert centre[0]-a*rad>1.20 and centre[0]+a*rad<3.65 and centre[2]-c*rad> -HIPS+.04 and centre[2]+c*rad<-.12
    masks=hull('narrow')
    gap=float(np.max(masks[:,:3]@centre+masks[:,3]-rad*np.linalg.norm(masks[:,:3]*ratio,axis=1)))
    assert gap>.04-1.e-12
    tr=np.cross(dirs,D-P)
    # Evaluate torques on weighted COMs directly via r cross F.
    com=b.com()
    pos=np.array([O+r0@(com[0]-O),J+r01@(com[1]-h+b.delta),K+r012@(com[2]-q0)])
    grav=np.triu(np.einsum('ijk,ik->ij',np.cross(pos[None,:,:]-P[:,None,:],[0.,0.,G0]),dirs))
    return dict(phi=np.rad2deg(phi),x=centre[0],z=centre[2],b=rad,kg=m,kg_335=335*m/MASS,point_x=D[0],
        point_y=D[1],point_z=D[2],part=label,vertex=int(idx),thorax=gap,theta1=np.rad2deg(ang[0]),
        theta2=np.rad2deg(ang[1]),theta3=np.rad2deg(ang[2])),(tr,grav,half,inward)
def verify_one(b,rule,rec,attrs):
    point,terms=attrs
    tr,grav,half,inward=terms
    row=model_row(b,**RULES[rule])
    weight=grav@row[4:]
    limits=TO*row[2]
    cap=row[1]*row[3]
    s,forces=conic_effort(tr,weight,limits,row[0],cap,half,inward,point['kg'],True)
    f=(forces[0]+forces[1]*MIRROR)*.5
    tor=tr@f+weight
    reaction=inward@f
    slack=np.linalg.norm(f-inward*reaction)-row[0]*reaction
    assert max(abs(f[0]),abs(2*f[2]-G0*point['kg']),slack)<1.e-3
    assert np.max(abs(tor)/limits)<=s['required']+1.e-6
    score=1./s['required']
    return rec|point|s|dict(score=score,score_335=score/S335,load_cap=cap,torque_scalar=row[2],
        unloaded=max(abs(weight)/limits),tau0=tor[0],tau1=tor[1],tau2=tor[2],g0=weight[0],g1=weight[1],g2=weight[2],
        mu=row[0],arm_kg=sum(row[4:]),squeeze=f[1],per_hand=f[2],reaction=reaction,friction=slack)
def manifest(stop=None):
    rows=[];examples=[];witness=[]
    for id0,(name,shape,b) in enumerate(cells()):
        if stop is not None and id0>=stop:break
        f=disk(name,shape,b);meta=get(f.with_suffix('.json'))
        assert sha(f)==meta['sha'] and meta['plan']==sha(EFFORT/'design.json')
        fixed=dict(name=name,build=b.key,L=b.L,gap=b.gap,rule=b.rule,orientation=b.orientation,shape=shape)
        with np.load(f) as obj:
            work=obj['results'];v=obj['vertex']
        for i,h,j in product((0,1),range(len(HINGES)),range(len(RULES))):
            m=work[i,h,j]
            key=fixed|dict(connected=i,motion=HINGES[h],condition=list(RULES)[j])
            result=dict(top=m[0,0],band_top=m[1,0],kg_peak=m[2,0]/G0,kg_335_peak=m[3,0]/G0*335./MASS,
                placed=int(m[0,3]),band=int(m[1,3]),adult=int(m[2,3]),juvenile=int(m[3,3]))
            rows.append(key|result)
            for k in range(4):
                if m[k,0]<=0:continue
                ex=key|dict(goal=GOAL[k],pose=int(m[k,1]),angle=int(m[k,2]),vid=int(v[i,h,j,k]),value=m[k,0])
                examples.append(ex)
    return pd.DataFrame(rows),pd.DataFrame(examples)
KEY=['name','build','shape','pose','angle','vid']
def verify_instances(ex):
    configs={b.key:b for b in settings()}
    q=ex[KEY+['condition']].drop_duplicates()
    out=[];t=perf_counter()
    for name,g in q.groupby('name',sort=False):
        theta=geometry(name)[1]
        cache={}
        for row in g.itertuples(index=False):
            key=tuple(row[:6])
            b=configs[row.build]
            if key not in cache:
                data=exact_point(b,theta[row.pose],row.shape,np.deg2rad(PHASE[row.angle]),row.vid)
                cache[key]=data
            out.append(verify_one(b,row.condition,row._asdict(),cache[key]))
        print('independent equilibrium',name,len(cache),len(out),round(perf_counter()-t,2),flush=True)
    return pd.DataFrame(out)
def confirm(summary,ex,check):
    x=ex.merge(check,on=KEY+['condition'],how='left',validate='m:1')
    pred=np.where(x.goal.str.startswith('payload'),x.kg*G0,x.score)
    err=abs(x.value-pred)/np.maximum(1.,abs(x.value))
    assert np.isfinite(pred).all() and err.max()<1.e-6,(err.max(),x.loc[err.idxmax()])
    assert (x.loc[x.goal=='payload_adult','score']>=1.-1.e-6).all()
    assert (x.loc[x.goal=='payload_juvenile','score_335']>=1.-1.e-6).all()
    assert x.loc[x.goal=='fraction_band','kg_335'].between(9,12).all()
    return dict(cells=len(summary),maxima=len(ex),solves=len(check),contacts=len(check[KEY].drop_duplicates()),relative=err.max(),
        primal=check.solver_primal.max(),dual=check.solver_dual.max(),gap=check.solver_gap.max(),status=check.solved.value_counts().to_dict())
def test():
    a,x=manifest(5)
    y=verify_instances(x)
    print(confirm(a,x,y))
if __name__=='__main__':test()