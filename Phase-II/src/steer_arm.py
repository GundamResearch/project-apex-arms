"""BZ. Net shoulder rotation at a tilted axis. No change of angular magnitude."""
from hold import *
from hold_score import oscillator
from arc_clearance import obstructed,relative,SAFE
from functools import lru_cache
from itertools import product
import near
BZ=wh.BW/'axis_choice'
def basis():
    a=-geom()[4];z=EZ-EZ.dot(a)*a
    b=z/np.linalg.norm(z)
    return a,b,np.cross(a,b)
def turnvector(d,phi):
    a,b,c=basis()
    d,t=np.deg2rad([d,phi])
    return np.cos(d)*a+np.sin(d)*(np.cos(t)*b+np.sin(t)*c)
@lru_cache
def basis_ball():
    u=wh.mul(-1,wh.anatomy('basis')[1][0])
    z=wh.add((wh.A(0),wh.A(0),wh.A(1)),wh.mul(-u[2],u))
    b=wh.mul(1/wh.norm(z),z)
    return u,b,wh.cross(u,b)
def ball_axis(d,phi):
    u,v,w=basis_ball()
    h=wh.add(wh.mul(phi.cos(),v),wh.mul(phi.sin(),w))
    return wh.add(wh.mul(d.cos(),u),wh.mul(d.sin(),h))
def proof(g,kg,stop,d,az,wrist):
    p,q,U=wh.link_vectors(transfer=g)
    _,delta,O,known=wh.coordinate()
    T=wh.rad(stop);W=wh.rad(wrist)
    a=ball_axis(wh.rad(d),wh.rad(az))
    X=wh.raw_integer('RightHand')
    A=wh.add(p,q)
    tcp=wh.add(wh.raw_point(X[VID]-known),wh.mul(-1,delta))
    D=wh.add(O,wh.rot(a,T)(wh.add(A,wh.rot(U[2],W)(tcp))))
    b=wh.radius(int(kg));co=-D[1]/b;si=-(1-co*co).sqrt()
    n=(wh.A(0),wh.val('.7')*co,si)
    n=wh.mul(1/wh.norm(n),n)
    v=wh.rot(U[2],-W)(wh.rot(a,-T)(n))
    gap,hits=upper(X-X[VID],v)
    assert hits==1 and gap.is_zero()
    speed=[]
    for theta in (wh.A(0),T):
        proj=wh.cross(wh.rot(a,-theta)(n),a)
        r=wh.rot(U[2],-W)(proj)
        floor=wh.dot(A,proj)-wh.dot(r,delta)-wh.integer_hull(wh.mul(-1,r))
        assert floor>0
        speed.append(str(floor))
    return dict(D=[str(x) for x in D],axis=[str(x) for x in a],co=str(co),si=str(si),offset=str(wh.val('.7')*b*si),
        support=str(gap),hits=hits,points=len(X),speed=speed,precision=wh.ctx.prec)
def initial(b,wrist):
    return forward(b,np.deg2rad([[0.,0.,wrist]]))
def swing(b,s,a,wrist):
    T=initial(b,wrist)[0][0]
    r=Rotation.from_rotvec(np.atleast_1d(np.deg2rad(s))[:,None]*a).as_matrix()
    F=r[:,None]@T
    O=geom()[0]
    F[:,:,:,3]+=(O-r@O)[:,None]
    return F
def state(b,s,a,wrist):
    V,J,U,C=near.pose(b,0.,wrist)
    r=Rotation.from_rotvec(np.deg2rad(s)*a)
    def f(x):return r.apply(x-J[0])+J[0]
    U=r.apply(U);U[0]=a
    return list(map(f,V)),f(J),U,f(C)
def quick(d,az,kg,wrist=0.,stop=60.,step=0.,squeeze=None):
    b=Shift(step=step)
    a=turnvector(d,az)
    V,J,U,C=state(b,stop,a,wrist)
    D=V[2][VID];r=(kg/(4*np.pi*950*.49/3.))**(1/3)
    if D[1]<=-r:return None
    lat=np.sqrt(1.-(D[1]/r)**2)
    n=sc.direction(np.array([0.,-.7*D[1]/r,-lat]))
    off=-.7*r*lat
    half=np.array([0.,D[1],-off])
    w=condition(b)[4:]
    M=np.stack([np.sum(np.cross(C[k:]-J[k],EZ)*w[k:,None]*G0,axis=0) for k in range(3)])
    tr=np.cross(U,D-J);g=(U*M).sum(axis=1)
    if n[1]+n[2]<=0.:return None
    if squeeze is None:squeeze=np.ceil(kg*G0*.5*(n[1]-n[2])/(n[1]+n[2])*1.025)
    f=np.array([0.,squeeze,kg*G0*.5])
    torque=M+np.cross(D-J,f)
    ratio=np.linalg.norm(f-n*(f@n))/(f@n)
    np.testing.assert_allclose(tr@f+g,np.sum(U*torque,axis=1),atol=1.e-11)
    sup=np.max((V[2]-D)@n)
    out=dict(step=step,kg=kg,tilt=d,azimuth=az,stop=stop,wrist=wrist,radius=r,offset=off,normal=n.tolist(),
             squeeze=squeeze,pressure=f@n,mu_required=ratio,shoulder_total=np.linalg.norm(torque[0]),
             torque=(tr@f+g).tolist(),effort=max(abs(tr@f+g)/TO),support_error=sup)
    return out,(b,a,V,J,U,C,D,half,n,f,g,tr,M)
def pick(kg,az,wrist,stop=60.,step=0.,lat=.075):
    b=Shift(step=step);V,J,U,C=near.pose(b,0.,wrist)
    r=(kg/(4*np.pi*950*.49/3.))**(1/3)
    def obj(d):
        a=turnvector(d,az)
        y=Rotation.from_rotvec(np.deg2rad(stop)*a).apply(V[2][VID]-J[0])+J[0]
        return y[1]+r*np.sqrt(1.-lat**2)
    hi=0
    while hi<60 and obj(hi)<0:hi+=.5
    if hi==0 or obj(hi)<0:return
    d=round(brentq(obj,0,hi),5)
    return quick(d,az,kg,wrist,stop,step)
def sweep(b,a,stop,wrist,part,mirror):
    V,J,U,C=near.pose(b,0.,wrist)
    h=np.linalg.norm(np.cross(V[part]-J[0],a),axis=1).max()+1.e-6
    limb=tissue(part,b);ax=axis()
    depth=5;active=np.arange(32)
    trace=[];checks=0
    while len(active):
        width=1<<depth;positions=stop*(active+.5)/width
        f=swing(b,positions,a,wrist)[:,part].copy()
        if mirror:f[:,1]*=-1.
        pad=h*.5*np.deg2rad(stop)/width+SAFE
        bad=obstructed(limb,ax,f,np.full(len(f),pad))
        take=np.unique(np.linspace(0,len(f)-1,4,dtype=int))
        cpu=obstructed(limb,ax,f[take],np.full(len(take),pad),False)
        np.testing.assert_array_equal(bad[take],cpu)
        checks+=len(take)
        trace.extend(dict(level=depth,cell=int(i),pad=pad,pairs=int(n)) for i,n in zip(active,bad))
        active=(active[bad>0,None]*2+np.array([0,1])).ravel()
        if depth>23 or len(active)>512:raise ArithmeticError((part,mirror,depth,len(active)))
        depth+=1
    assert sum(2.**-item['level'] for item in trace if item['pairs']==0)==1.
    return dict(part=part,mirror=mirror,guard=SAFE,max_depth=depth-1,radius=h,cpu_cases=checks,faces=len(limb.v),trace=trace)
def verify(d,az,kg,wrist=0.,stop=60.,step=0.,squeeze=None,collision=True):
    meta,(b,a,V,J,U,C,D,half,n,f,g,tr,M)=quick(d,az,kg,wrist,stop,step,squeeze)
    assert abs(meta['support_error'])<1.e-11 and meta['mu_required']<1. and meta['effort']<1.
    assert meta['shoulder_total']<TO[0] and 0.<meta['pressure']<650.
    balls=proof(step,kg,stop,d,az,wrist)
    np.testing.assert_allclose(D,[float(wh.A(x).mid()) for x in balls['D']],rtol=0,atol=1.e-13)
    T=swing(b,[stop],a,wrist)[0]
    for j,(pts,frame) in enumerate(zip(arm.bones(),T)):
        np.testing.assert_allclose(b.bone(j,pts[0])@frame[:,:3].T+frame[:,3],V[j],rtol=0,atol=1.e-13)
    r=meta['radius'];off=meta['offset']
    A,K,Z,H=near.pose(b,0.,0.)
    bound=np.linalg.norm(A[2]-K[2],axis=1).max()*abs(np.deg2rad(wrist))
    assert -A[2][:,1].max()-bound>r and A[2][:,0].min()-bound>.52
    B,K,Z,H=near.pose(b,0.,wrist)
    y=[-(projection(v-K[0],a,EY,0.,np.deg2rad(stop))+K[0,1]).max() for v in B]
    x=[-(projection(v-K[0],a,[-1.,0.,0.],0.,np.deg2rad(stop))-K[0,0]).max() for v in B]
    assert min(y[:2])>r+1.e-5 and min(y)>.1 and min(x)>.52
    # A bound by link lengths applies to all unloaded arm gravitation moments.
    weights=condition(b)[4:]
    ma=np.linalg.norm(geom()[1:3],axis=1)@b.lengths[:2]+np.linalg.norm(b.delta)+np.linalg.norm(C[2]-J[2])
    assert all(np.linalg.norm(C[k]-J[0])<ma for k in range(3))
    grav=ma*G0*weights.sum()
    assert grav<TO.min()
    solver,forces=conic_effort(tr,g,TO,1.,650.,half,n,kg,True)
    assert solver['required']<=meta['effort']+1.e-7
    center=D-half
    axial=inspect_object(pd.DataFrame([dict(x=center[0],z=center[2],b=r,shape='wide')]))
    assert axial.axis_clear[0]>2.*abs(off)
    edge=support_range(V[2]-D,n)
    G=sc.basis(np.stack([half,half*[1.,-1.,1.]]),np.stack([n,n*[1.,-1.,1.]]))
    assert np.linalg.matrix_rank(G)==5
    meta.update(ball=balls,point_rank=5,axis=a.tolist(),center=center.tolist(),point=D.tolist(),normal=n.tolist(),
        sign=-1,step=step,inertia=kg*(.4*(.7*r)**2+off**2),above_min=edge[0],above_max=edge[1],
        solver=solver,minimum_forces=forces.tolist(),axial_clearance=axial.axis_clear[0],
        y_min=y,x_min=x,free_moment_bound=grav)
    osc=[];traces=[]
    for side in [-1,1]:
        rec,frame=oscillator(meta,(n,g,tr),side)
        rec['restoring']=bool(rec['restoring'])
        f0=frame[['reaction_x','reaction_y','reaction_z']].values
        norms=np.linalg.norm(np.cross(D-J[0],f0)+M[0],axis=1)
        rec['total_shoulder_max']=norms.max()
        assert norms.max()<TO[0]
        osc.append(rec);traces.append(frame)
    meta['oscillator']=osc
    if collision:
        shoulder=[sweep(b,a,stop,wrist,j,m) for j,m in product(range(3),[False,True])]
        if wrist==0.:
            from arc_clearance import set_fixed
            internal=set_fixed(b,SAFE)
            assert not any(internal)
        else:
            assert wrist==near.WRIST
            T0=initial(b,0.)[0]
            pad=obstructed(tissue(1,b),tissue(0,b),relative(T0[:,1],T0[:,0]),np.array([SAFE]),False)
            assert pad[0]==0
            internal=[near.cover(b,stop,*arg) for arg in [(2,0,False),(2,1,False),(2,'base',False),(2,'base',True)]]
        meta.update(sweep=shoulder,internal=internal)
    return meta,pd.concat(traces)

def min_tilt(kg,wrist,lat,stop=60.,step=0.):
    from scipy.optimize import minimize_scalar
    b=Shift(step=step);V,J,U,C=near.pose(b,0.,wrist)
    r=(kg/(4*np.pi*950*.49/3.))**(1/3)
    def optimum(d):
        def cost(a):
            v=Rotation.from_rotvec(np.deg2rad(stop)*turnvector(d,a)).apply(V[2][VID]-J[0])+J[0]
            return -v[1]
        return minimize_scalar(cost,bounds=(270.,360.),method='bounded')
    def off(d):return optimum(d).fun-r*np.sqrt(1.-lat*lat)
    h=brentq(off,0,45.)
    azi=round(optimum(h).x,5)
    return pick(kg,azi,wrist,stop=stop,step=step,lat=lat)[0]
def main():
    BZ.mkdir(parents=True,exist_ok=True)
    wr=[0.,near.WRIST]
    fail=[]
    for kg,wrist in product([60,80],wr):
        s=pick(kg,320,wrist,lat=.075)[0]
        fail.append(s)
    put(BZ/'initial.json',fail)
    cases=[fail[0]]+[min_tilt(kg,wrist,lat) for kg,wrist,lat in product([60,80],wr,[.02,.04])]
    t=perf_counter();items=[];traces=[]
    with Meter(.3) as log:
        for j,c in enumerate(cases):
            log.active=f'{j}_tilt_{c["tilt"]}'
            k=['tilt','azimuth','kg','wrist','stop','step','squeeze']
            a,df=verify(*(c[n] for n in k))
            print(j,*[a[n] for n in k],a['effort'],a['oscillator'][0]['period'],round(perf_counter()-t,3),flush=True)
            items.append(a)
            df['case']=j;traces.append(df)
            put(BZ/'scenes.json',items)
    pd.concat(traces).to_csv(BZ/'rock.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    ds=[dict(case=i,**{k:v for k,v in a.items() if not isinstance(v,(dict,list))})|
       dict(period=a['oscillator'][0]['period'],sweep_tests=sum(len(m['trace']) for m in a['sweep'])) for i,a in enumerate(items)]
    pd.DataFrame(ds).to_csv(BZ/'witness.csv',index=False)
    put(BZ/'witness.json',dict(seconds=perf_counter()-t,device=log.stats(),cases=len(items)))
if __name__=='__main__':main()
