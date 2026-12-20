"""BW3. A whole-mesh support bound over all continuous shoulder, elbow and wrist angles."""
from arm_bound import *
from arm_surface import source_default,SRC_SHA,bones,T
from allocation import BW,axes
import zipfile,re,zlib
import mechanics as body
import pandas as pd
from itertools import product
from scipy.spatial.transform import Rotation
from decimal import Decimal
PROOF=BW/'whole'
U0=1000000
U1=1000000000
@lru_cache
def raw_integer(element):
    src=source_default()
    assert sha(src)==SRC_SHA
    with zipfile.ZipFile(src) as z:
        b=z.read(next(k for k in z.namelist() if k.endswith('/'+element+'.obj')))
    vals=re.findall(rb'^v +(.+)$',b,re.M)
    points=[]
    for s in vals:
        y=[Fraction(f.decode())*U0 for f in s.split()]
        assert all(v.denominator==1 for v in y)
        points.append(list(map(int,y)))
    return np.array(points,dtype=np.int64)
@lru_cache
def coordinate():
    a=json.loads((T/'arm_facts.json').read_text(),parse_float=Decimal)
    b=json.loads((RAW/'reference_body.json').read_text(),parse_float=Decimal)
    known=np.array([1481500,-643574,2171170],dtype='i8')
    wrist=tuple(val(v)+val(w) for v,w in zip(a['pins']['Wrist'],b['hip_origin']))
    delta=tuple(v-val(int(w))/U0 for v,w in zip(wrist,known))
    shoulder=tuple(val(v) for v in a['pins']['Shoulder'])
    assert norm(delta)<val('1.e-13')
    return wrist,delta,shoulder,known
@lru_cache
def digit():
    _,_,_,known=coordinate()
    z=raw_integer('RightHand')-known
    assert len(z)==len(bones()[2][0]) and abs(z).max()<U0
    return np.ascontiguousarray(np.c_[np.maximum(z,0),np.minimum(z,0)],'i8')
def integer_hull(v):
    # Every component of v is an interval. Dot with all original vertices using
    # outward decimal coefficients. Verify that int64 never comes near overflow.
    hi=[int((x*U1).upper().ceil().unique_fmpz()) for x in v]
    lo=[int((x*U1).lower().floor().unique_fmpz()) for x in v]
    q=np.array(hi+lo,dtype='i8')
    assert abs(q).max()<100*U1 and int(abs(q).max())*U0*6<2**62
    return A(int((digit()@q).max()))/(U0*U1)
def link_vectors(transfer=0,additional=0,fraction=None,gap=18):
    b,u=anatomy('basis')
    p,q=b[:2]
    f=(norm(q)/(norm(p)+norm(q))) if fraction is None else val(fraction)
    d=val(transfer)/1000+val(additional)*f/1000
    h=val(additional)/1000-d
    z=tuple(map(val,['.514','-.306','-.802']))
    extra=mul(val(gap)/1000/norm(z),z)
    return mul(1+h/norm(p),p),add(mul(1+d/norm(q),q),extra),u
def bound(transfer=0,range0='1.5',stop='5',limit='.345',gap=18,additional=0,fraction=None,cuts=None,maximum=100000):
    p,q,u=link_vectors(transfer,additional,fraction,gap)
    _,tip,O,_=coordinate()
    scale=Fraction(range0)
    limits=bounds('basis',scale)
    if stop is not None:limits[2]=(limits[2][0],min(limits[2][1],Fraction(stop)))
    weight=[.82,.45,.245]
    start=tuple(rad(y) for y,z in limits);width=tuple(rad(z-y) for y,z in limits)
    size=[k*float(x.mid()) for k,x in zip(weight,width)]
    @lru_cache(maxsize=8192)
    def span(i,k,t):
        c=start[i]+(2*t+1)*width[i]/(1<<(k+1))
        d=width[i]/(1<<(k+1))
        return (c-d).union(c+d)
    @lru_cache(maxsize=8192)
    def base(j):
        return rot(u[0],-span(0,*j))((A(0),A(1),A(0)))
    @lru_cache(maxsize=8192)
    def fore(j,k):
        r0=base(j);r1=rot(u[1],-span(1,*k))(r0)
        return r1,O[1]+dot(p,r0)+dot(q,r1)
    stack=[((0,0),)*3];trace=bytearray();leaves=0;vol=Fraction(0);depth=0
    target= -val(limit);peak=-1.e8
    while stack:
        block=stack.pop()
        r1,cen=fore(block[0],block[1])
        v=rot(u[2],-span(2,*block[2]))(r1)
        top=cen-dot(v,tip)+integer_hull(v)
        if cuts is not None:action=cuts[len(trace)]
        elif top<target:action=3
        else:action=max(range(3),key=lambda i:size[i]/(1<<block[i][0]))
        if action==3:
            if not top<target:raise ValueError('unproven leaf')
            leaves+=1;level=sum(y[0] for y in block)
            depth=max(depth,level)
            vol+=Fraction(1,1<<level);peak=max(peak,float(top.upper()))
        else:
            n,m=block[action]
            if n>44 or len(trace)>maximum:raise ArithmeticError((transfer,range0,stop,limit,block,top))
            for bit in [1,0]:
                stack.append(block[:action]+((n+1,2*m+bit),)+block[action+1:])
        trace.append(action)
    assert vol==1 and leaves*2-1==len(trace)
    return dict(nodes=len(trace),leaves=leaves,depth=depth,radius_display=-peak),bytes(trace)
def raw_point(v):return tuple(A(int(k))/U0 for k in v)
def crossing(angle='5',hand_face=12763,elbow_face=235):
    # All three forearm vertices are past the end of the distal growth zone.
    wrist=coordinate()[0];B,U=anatomy('basis')
    xh=raw_integer('RightHand')[bones()[2][1][hand_face]]
    xf=raw_integer('RightForearm')[bones()[1][1][elbow_face]]
    h=[rot(U[2],rad(angle))(add(raw_point(v),mul(-1,wrist))) for v in xh]
    f=[add(raw_point(v),mul(-1,wrist)) for v in xf]
    assert all(1+dot(y,B[1])/dot(B[1],B[1])>val('.75') for y in f)
    sub=lambda a,b:add(a,mul(-1,b))
    found=[]
    for tag,(moving,tri) in enumerate([(h,f),(f,h)]):
        p,q,r=tri
        e=sub(q,p);g=sub(r,p);n=cross(e,g)
        for j in range(3):
            x=moving[j];y=moving[(j+1)%3]
            alpha=dot(sub(p,x),n)/dot(sub(y,x),n)
            v=sub(add(x,mul(alpha,sub(y,x))),p)
            a=dot(cross(v,g),n)/dot(n,n);b=dot(cross(e,v),n)/dot(n,n)
            if alpha>0 and alpha<1 and a>0 and b>0 and a+b<1:
                ds=[dot(sub(t,p),n)/norm(n) for t in (x,y)]
                assert ds[0]*ds[1]<0
                found.append(dict(reverse=tag,segment=j,alpha=str(alpha),u=str(a),v=str(b),other=str(1-a-b),
                    endpoint_distance=[str(k) for k in ds]))
    assert found
    return dict(angle=angle,right_arm_face=elbow_face,right_hand_face=hand_face,traversals=found)
def radius(m):return (val(m)*3/(4*A.pi()*950*val('.49'))).root(3)
def run_first():
    print(crossing())
    cases=[dict(limit='.355',stop='5'),dict(limit='.327',stop=None)]
    for cfg in cases:
        t=perf_counter()
        m,c=bound(**cfg)
        print(m,perf_counter()-t,flush=True)
if __name__=='__main__':run_first()