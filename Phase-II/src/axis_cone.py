"""BZ2. Certified upper on the hemisphere swept by any rotation axis in a cap."""
from whole_hand import *
from steer_arm import BZ,basis_ball
from moments import cpu,ptr
from functools import lru_cache
import ctypes as ct
from math import floor
YY=(A(0),A(1),A(0))
SCALE=10**10
BASE=SCALE*U0
@lru_cache
def vertices():
    return np.ascontiguousarray(raw_integer('RightHand')-coordinate()[3],dtype=np.int64)
@lru_cache
def scale_bound():
    x=vertices()
    return int(abs(x).max()),int(abs(x).sum(1).max()),int((x*x).sum(1).max())
@lru_cache
def exact_support():
    txt=(ROOT/'src/types.h').read_text()+'\n'+(ROOT/'src/cone_projection.h').read_text()
    f=cpu(txt).linear_support;f.restype=ct.c_int64
    return f
def floor_rigorous(y):
    n=int(y.lower().floor().unique_fmpz())
    assert y-n<2 and y-n>-1
    return n
def worst(values,independent=False):
    k=[]
    for u,v in values:
        k.append([floor_rigorous(u*BASE)]+[floor_rigorous(x*SCALE) for x in v])
    mx,L,_=scale_bound()
    assert sum(abs(c)+sum(abs(y)*mx for y in vec) for c,*vec in k)<2**62
    a=np.array(k,'i8')
    h=vertices()
    r=exact_support()(ptr(h),ptr(a),ct.c_int(len(h)))
    if independent:
        y=a[:,0,None]+a[:,1:]@h.T
        assert r==int((y[0]+abs(y[1:]).sum(axis=0)).max())
    # Every rounded coefficient differs from every enclosed value by <2 grid units.
    return A(r+12*(1+L))/BASE
def sub(a,b):return add(a,mul(-1,b))
def rig(s,d,phi):
    # h = R(axis, -s) y; d and phi are spherical coordinates of the rotation axis.
    u,v,w=basis_ball()
    h=add(mul(phi.cos(),v),mul(phi.sin(),w))
    a=add(mul(d.cos(),u),mul(d.sin(),h))
    ad=sub(mul(d.cos(),h),mul(d.sin(),u))
    ap=mul(d.sin(),add(mul(-phi.sin(),v),mul(phi.cos(),w)))
    e=rot(a,-s)(YY)
    def change(k):
        return add(mul(-s.sin(),cross(k,YY)),mul(1-s.cos(),add(mul(k[1],a),mul(a[1],k))))
    return e,mul(-1,cross(a,e)),change(ad),change(ap)
def field(p,q,U,s,e,w,d,phi):
    _,bias,O,_=coordinate()
    h,ds,dd,dg=rig(s,d,phi)
    L=rot(U[1],-e);R=rot(U[2],-w)
    def pos(c,z):
        r=R(z)
        return c+dot(q,z)-dot(r,bias),r
    def lift(k):return pos(dot(p,k),L(k))
    a,v=lift(h);y=L(h)
    we=pos(A(0),mul(-1,cross(U[1],y)))
    zw=mul(-1,cross(U[2],v))
    return [(a+O[1],v),lift(ds),we,(-dot(zw,bias),zw),lift(dd),lift(dg)]
def dot_at(values,point):
    z=raw_point(vertices()[point])
    return [c+dot(v,z) for c,v in values]
def case_shape(stop=60.,wrist='wall',step=0.,kg=60,slope=0.,extra=0.,gap=18,flex=True):
    return dict(stop=stop,wrist=wrist,step=step,kg=kg,slope=slope,extra=extra,gap=gap,flex=flex)
def domain(c,tilt):
    t=Fraction(str(c['stop']));assert t<=60
    q=t*Fraction(5,16)
    W={'neutral':(0,0),'wall':(-q,min(q,Fraction(413,100))),'free':(-q,q)}[c['wrist']]
    return [(0,t),(0,t*Fraction(9,8) if c['flex'] else 0),W,(0,Fraction(str(tilt))),(0,360)]
def links(c):return link_vectors(c['step'],c['extra'],c['slope'],c['gap'])
def curvature(P,Q,D,m):
    # L=[|z|, |z_e|, |z_w|]. For s<=60 and a unit da perpendicular to a,
    # |h_a da| <= sin s + 1-cos s < 1.5, |h_sa da| <= cos s + sin s < 1.5.
    # |h_aa| <= 2(1-cos s) <= 1. Spherical second derivatives of a have
    # bounds 1,1,m in dd,dphi,phiphi where |sin d|<=m.
    L=[P,Q,D]
    z=[[L[max(i,j)] for j in range(3)]+[k*val('1.5'),k*val('1.5')*m] for i,k in enumerate(L)]
    z.append([t[3] for t in z]+[P*val('2.5'),P*(val('1.5')+m)])
    z.append([t[4] for t in z]+[P*m*(val('1.5')+m)])
    return z
def proof(c,tilt,trace=None,independent=False,limit=200000):
    p,q,U=links(c)
    box=domain(c,tilt)
    radius0=radius(c['kg'])
    D=A(scale_bound()[2]).sqrt()/U0+val('1e-12')
    assert norm(coordinate()[1])<val('1e-12')
    K=norm(q)+D;L=norm(p)+K
    lower=[rad(x) for x,y in box];width=[rad(y-x) for x,y in box]
    H=curvature(L,K,D,min(A(1),width[3]))
    @lru_cache(maxsize=16000)
    def cell(j,n,i):
        d=width[j]/(1<<(n+1))
        return lower[j]+(2*i+1)*d,d
    stack=[((0,0),)*5]
    tape=bytearray();leaves=0;volume=Fraction(0);peak=-1.e8;depth=0
    while stack:
        b=stack.pop()
        center,h=zip(*[cell(j,*v) for j,v in enumerate(b)])
        F=field(p,q,U,*center)
        terms=[F[0]]+[(w*d,mul(d,x)) for (w,x),d in zip(F[1:],h)]
        r=[h[i]*sum(x*d for x,d in zip(row,h))/2 for i,row in enumerate(H)]
        upp=worst(terms,independent and len(tape)%101==0)+sum(r)
        if trace is not None:action=trace[len(tape)]
        elif upp< -radius0:action=5
        else:action=max(range(5),key=lambda j:float(r[j].mid()))
        if action==5:
            assert upp< -radius0
            leaves+=1;k=sum(j[0] for j in b);volume+=Fraction(1,1<<k);depth=max(depth,k)
            peak=max(peak,float(upp.upper()))
        else:
            n,i=b[action]
            if n>36 or len(tape)>limit:raise ArithmeticError((c,tilt,len(tape),b,upp))
            for bit in (1,0):stack.append(b[:action]+((n+1,2*i+bit),)+b[action+1:])
        tape.append(action)
    assert volume==1 and 2*leaves-1==len(tape)
    return dict(nodes=len(tape),depth=depth,leaves=leaves,peak=peak),bytes(tape)

@lru_cache(maxsize=500)
def pose_candidates(stop,wrist,step,extra,slope,gap):
    from scipy.spatial import ConvexHull
    p,q,U=link_vectors(step,extra,slope,gap)
    _,bias,O,_=coordinate()
    def vec(x):return np.array([float(k.mid()) for k in x])
    W=float(domain(case_shape(stop=stop,wrist=wrist),0)[2][1])
    ids=ConvexHull(vertices()).vertices
    v=vertices()[ids]/U0-vec(bias)
    rel=vec(p)+vec(q)+Rotation.from_rotvec(np.deg2rad(W)*vec(U[2])).apply(v)
    return rel,ids,W,float(O[1])
def witness(c):
    from steer_arm import basis
    from scipy.optimize import brentq,minimize_scalar
    s=c['stop'];r=float(radius(c['kg']).mid())
    rel,ids,W,y0=pose_candidates(s,c['wrist'],c['step'],c['extra'],c['slope'],c['gap'])
    A,B,C=basis()
    ts=np.deg2rad(s)
    def scan(dx,psi):
        pc=np.atleast_1d(np.deg2rad(psi));d=np.deg2rad(dx)
        a=np.cos(d)*A+np.sin(d)*(np.cos(pc)[:,None]*B+np.sin(pc)[:,None]*C)
        n=Rotation.from_rotvec(-ts*a).apply([0.,1.,0.])
        h=rel@n.T
        i,j=np.unravel_index(h.argmax(),h.shape)
        return h[i,j]+y0+r,int(ids[i]),float(np.rad2deg(pc[j]))
    def peak(t):
        z,k,p=scan(t,np.arange(0.,360.,10.))
        res=minimize_scalar(lambda q:-scan(t,q)[0],bounds=(p-10,p+10),method='bounded')
        return scan(t,res.x)
    m=0
    if peak(0)[0]<0:
        for i in range(5,91,5):
            if peak(i)[0]>=0:
                m=brentq(lambda t:peak(t)[0],i-5,i,xtol=1.e-10);break
        else:return None
    t=np.ceil(m*1.e5+1.)*1.e-5 if m>0 else 0.
    upper=f'{t:.5f}';z,j,p=peak(float(upper))
    return dict(high=upper,point=j,azimuth=f'{p:.6f}',wrist_deg=W)
def check_point(c,a):
    _,_,O,_=coordinate()
    h=[rad(x) for x in [c['stop'],0,a['wrist_deg'],a['high'],a['azimuth']]]
    y=dot_at(field(*links(c),*h),a['point'])[0]
    assert y+radius(c['kg'])>0,(y,a,c)
    return float((y+radius(c['kg'])).mid())
def certify_case(c):
    v=witness(c)
    errors=[]
    if v is not None:
        v['point_slack']=check_point(c,v)
        candidates=[max(0.,float(v['high'])-k) for k in [.0001,.001,.01,.1,.5,1.,2.,5.,10.]]
    else:
        v=dict(high=None,point=None,azimuth=None,wrist_deg=None,point_slack=None)
        candidates=[90.,80.,70.,60.,55.,50.,40.,30.,20.,10.,0.]
    cache=None
    for val0 in candidates+[0.]:
        low=f'{val0:.5f}'
        if val0==0.:
            d=dict(nodes=0,leaves=0,depth=0,peak=None);cache=b'';break
        try:
            d,cache=proof(c,low,limit=30000)
            break
        except ArithmeticError as error:errors.append(low)
    return dict(**c,**v,low=low,gap_deg=None if v['high'] is None else float(v['high'])-float(low),failed=errors,**d),cache
def repeat(b):
    c,m,tape=b
    assert c=={k:m[k] for k in c}
    if m['high'] is not None:check_point(c,m)
    if m['nodes']:
        stats,t=proof(c,m['low'],trace=tape,independent=True)
        assert t==tape and stats['nodes']==m['nodes']
    return m['nodes']
