"""CO7b. Finite commands with a nonzero error disk in any azimuth."""
from choose_axis import *
from axis_confusion import clear
import cap_geometry as cg
from fractions import Fraction as F
from io_apex import OUT
from collections import Counter
from time import perf_counter
from functools import lru_cache
from itertools import product
import sys
BASE=OUT/'object/allocation/axis_choice/apposition/precision'
def exact(x):return F(str(x))
def interval_of(x):return interval(val(x[0]),val(x[1]))
def midpoint(x):return (x[0]+x[1])/2
def split(p,k):
    a,b=p[k];m=(a+b)/2
    for z in [(m,b),(a,m)]:
        h=list(p);h[k]=z
        yield tuple(h)
def not_needed(p,h):
    x,y=[a if a>0 else b if b<0 else F(0) for a,b in p[:2]]
    return rad(x).cos()*rad(y).cos()<rad(h).cos()
def covering(n,d,q,h,lo,hi,force,ax,maxcount=90000,load_fraction=F(1)):
    u,v,w=cg.axis(0,0),cg.axis(90,q),cg.cross(cg.axis(0,0),cg.axis(90,q))
    a=Alternate(d,q,force)
    assert 0<load_fraction<=1
    if load_fraction!=1:
        a.p.y*=val(load_fraction);a.p.z*=val(load_fraction)
    @lru_cache(maxsize=30000)
    def axisbox(x,y):
        t=rad(d)+interval_of(x)*A.pi()/180
        s=interval_of(y)*A.pi()/180
        rot=add(mul(t.cos(),u),mul(t.sin(),v))
        a.u=r=add(mul(s.cos(),rot),mul(s.sin(),w))
        b=a.v[1]-dot(a.v,r)*r[1]
        c=cross(r,a.v)[1]
        g=cross(a.p.n,r)
        speed=dot(a.p.a,g)-integer_hull(neg(g))
        assert speed>0 and b<0 and c>0
        return r,b,c,speed
    t0=perf_counter()
    size=hi-lo;total=0;leaves=active=outside=0;deep=0
    maxT=F(0);maxE=maxP=0;minX=minB=1.;ostep=0
    counts=Counter();depths=Counter()
    stack=[(0,((-h,h),(-h,h),(lo,hi)))]
    while stack:
        k,p=stack.pop()
        deep=max(k,deep)
        active+=1
        x,y,m=p
        if k>2 and not_needed(p,h):
            outside+=1;total+=F(1,1<<k)
            continue
        a.u,a.b,a.c,a.speed=axisbox(x,y)
        a.bases=(neg(a.u),*a.bases[1:])
        record=a.item(interval_of(m),ax)
        if isinstance(record,str):
            counts[record]+=1
            if k>=51 or active>maxcount:
                return dict(active=active,complete=False,k=k,cell=str(p),reason=record,causes=dict(counts))
            weights=[(b-c)*v for (c,b),v in zip(p,[20,20,1])]
            j=weights.index(max(weights))
            stack.extend((k+1,z) for z in split(p,j))
            continue
        t=bound_target(record,MOVE,ax)
        minX=min(minX,t['axial']);minB=min(minB,t['narrow'])
        maxP=max(maxP,float(record['pressure'][1]))
        maxE=max(maxE,*[abs(float(z)) for z in record['torque'][1]])
        maxT=max(maxT,F(record['deg'][1]))
        depths[k]+=1;total+=F(1,1<<k);leaves+=1
    assert total==1 and leaves+outside==1+sum(counts.values()) and 2*(leaves+outside)==active+1
    return dict(active=active,complete=True,leaves=leaves,discarded=outside,depth=deep,causes=dict(counts),
                angles=axisbox.cache_info().currsize,depths=dict(depths),swept_to=str(maxT),
                max_elbow=maxE,max_pressure=maxP,min_axial=minX,min_body=minB,seconds=perf_counter()-t0)
def stop_bound(d,q,h,lo,eps=F(1,100)):
    u,v,w=cg.axis(0,0),cg.axis(90,q),cg.cross(cg.axis(0,0),cg.axis(90,q))
    a=Alternate(d,q)
    target=-wh.radius(lo)*a.co-a.p.o[1]-a.v[1]
    @lru_cache
    def terms(x,y):
        t=rad(d)+interval_of(x)*A.pi()/180
        s=interval_of(y)*A.pi()/180
        axis=add(mul(s.cos(),add(mul(t.cos(),u),mul(t.sin(),v))),mul(s.sin(),w))
        b=a.v[1]-dot(a.v,axis)*axis[1];c=cross(axis,a.v)[1]
        assert b<0 and c>0 and target>0
        theta=2*(target/(c+(c*c-(2*b+target)*target).sqrt())).atan()*180/A.pi()
        return theta
    stack=[(0,((-h,h),(-h,h)))]
    result=F(0);lower=F(0);leaves=0;skip=0
    while stack:
        k,p=stack.pop()
        if not_needed(p,h):skip+=1;continue
        t=terms(*p)
        hi=F(ceiling(t*10**6),10**6)
        lower=max(lower,F(floor(t*10**6),10**6))
        if (hi>lower+eps or hi>60) and k<17:
            stack.extend((k+1,z) for z in split(p,k%2))
        else:
            leaves+=1;result=max(result,hi)
    # Even where no sharp bound is found, a successful full load cover implies <=60.
    return min(F(60),result),dict(cells=leaves,skip=skip,upper=str(result))
@lru_cache
def axial_data():return Axial()
@lru_cache
def meshdata():return env.compact(arm.source_default())
def check(name,d,q,h,lo,hi,gap=10,force='1.025',mode='all',bits=192,load_fraction=F(1)):
    now=perf_counter()
    d,q,h,lo,hi,gap=map(exact,(d,q,h,lo,hi,gap))
    assert 0<=d and 0<h<2 and d+h<=20 and 30<=lo<hi<=80
    clear(bits)
    goal=gap*10**6;assert goal.denominator==1
    g=int(goal);ax=axial_data()
    key=BASE/f'{name}_{bits}.json'
    checks=dict(name=name,half_deg=str(h),d=str(d),q=str(q),low=str(lo),high=str(hi),move=MOVE,
                gap_nm=g,force=force,precision=bits)
    assert (load_fraction==1) != name.startswith('partial_')
    if load_fraction!=1:checks['partial']=str(load_fraction)
    if key.exists():
        old=get(key)
        assert all(old[k]==v for k,v in checks.items())
        print(name,'already covered')
        return old
    cv=covering(name,d,q,h,lo,hi,force,ax,load_fraction=load_fraction)
    print(name,cv,flush=True)
    checks['positive']=cv
    if not cv['complete'] or mode=='force':return checks
    stop,stats=stop_bound(d,q,h,lo)
    checks.update(angle=stats,stop=str(stop))
    reports=[]
    for left in (True,False):
        r=cg.sweep(meshdata(),left,d,q,h,stop,MOVE,g,levels=32,cap=21)
        reports.append(r)
        print(name,r,flush=True)
        if not r['complete']:return dict(**checks,spacing=reports)
    checks['spacing']=reports
    if mode=='noaxial':return checks
    V,J,U,C,W=ref()
    a=turnvector(float(d),float(q));offset=np.array(MOVE)*1e-9
    # For any arc angle <=60°, a change of axis by h moves each point by at
    # most 2 sin(t/2) |a-a0| radius <= rad(h) radius. Verify radius numerically.
    rmax=max(np.linalg.norm(x-J[0],axis=1).max() for x in V)
    assert rmax<1.19999
    margin=1.2*np.deg2rad(float(h))+1.e-6
    def maximum(v0,s):return float((projection(v0-J[0],a,s,0.,np.deg2rad(60.))+J[0]@s).max())
    # The proximal link has a much smaller proved radius (env.side).
    # For a 10% exploratory touch the global 1.2 m overestimate was inconclusive.
    if load_fraction==1:
        y=[-maximum(V0,EY)-margin for V0 in V]
    else:
        assert np.linalg.norm(V[0]-J[0],axis=1).max()<.411
        env.side(meshdata(),True)
        y=[-maximum(V0,EY)-(.411*np.deg2rad(float(h))+1.e-6 if j==0 else margin) for j,V0 in enumerate(V)]
    x=[-maximum(V0,-np.array([1.,0.,0.]))+offset[0]-margin for V0 in V]
    assert min(y[:2])>float(wh.radius(hi).upper())+.0001 and min(y)>.1 and min(x)>.52
    b=build_parcel(100,0)
    checks.update(radius=rmax,margin=margin,x=x,y=y)
    checks['sweep']=[shifted(b,a,j,m,offset,budget=margin) for j,m in product(range(3),[False,True])]
    checks['shells']=shells(float(d),offset,float(q))
    assert min(r['lower'] for r in checks['shells'] if r['shell']=='basis')>.05+margin
    checks['seconds']=perf_counter()-now
    checks['complete']=True
    print(name,'passed',round(checks['seconds'],2),flush=True)
    put(key,checks)
    return checks
CONTROL=dict(
  small=('19.9','314','0.1','30','73',10),
  large=('5.8','338','0.1','70','80',10),
  large72=('5.8','340','0.1','72','80',10))
if __name__=='__main__':
    for k in (sys.argv[1:] or CONTROL):check('control_'+k,*CONTROL[k])
