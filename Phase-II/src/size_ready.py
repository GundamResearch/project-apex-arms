"""CR5. Independent upper proof with quaternions and interval Newton."""
from pathlib import Path
import sys,os
HERE=Path(__file__).resolve().parent
if not (HERE/'model.py').exists():
    sys.path.insert(0,str(HERE/'referee'));sys.path.append(str(HERE.parent))
from model import *
from positive import projection_minimum,TIP
from verify import store
from time import perf_counter
from collections import Counter
Q=Fraction
# tilt, azimuth, half-angle, masses, gap, minimum reserve, arc upper bound
FILES={
 'l':('19.9','307.5','30','46.88','58.44'),
 'm':('12.0875','322.25','44.88','59.25','59.94'),
 'n':('8.4875','325.25','57.25','70.7','59.93'),
 'o':('5.9','336.75','68.7','80','59.97'),
 'e':('13.325','320','42','56','59.66'),
 'f':('9.8','325','53','66','59.79'),
 'g':('7.3','331','63','74','59.76'),
 'd':('5.85','337.5','70','80','59.72'),
 'r':('13.725','319.5','40.88','55','59.65'),
 's':('11.05','324','49','62','59.7'),
 't':('8.925','325.5','56','69','59.83'),
 'u':('7.25','329.5','63','74.7','59.77'),
 'probe':('19.9','307.5','30','80','58.44')}
def setting(name):
    d,q,l,u,t=map(Q,FILES[name])
    return d,q,Q('.1'),l,u,Q(10),Q('1.025'),t
def bisect(cell,j,stack):
    p=cell[j]
    s=sum(p)/2
    for z in [(s,p[1]),(p[0],s)]:
        stack.append(cell[:j]+(z,)+cell[j+1:])
def nearest(p):
    return p[0] if p[0]>0 else p[1] if p[1]<0 else Q(0)
def outside(x,y,h):
    return deg(nearest(x)).cos()*deg(nearest(y)).cos()<deg(h).cos()
def directions(base,d,q,x,y):
    # First set the meridional angle, then rotate about the local tangent.
    # For the primary calculation the second tilt is expanded in a moving frame.
    a=specified(base,H(d)+continuous(*x),q)
    v=specified(base,90,q+90)
    z=deg(continuous(*y))
    return plus(times(z.cos(),a),times(z.sin(),v))
def bound(z):
    return float(abs(z).upper())
def data(r):
    global hand,lever,gravity
    hand=r.lever(TIP)
    lever=[minus(plus(r.O,hand),pin) for pin in r.J]
    gravity=[r.selfgravity(j) for j in range(3)]
    for j,cap in enumerate([360,189,54]):
        assert squares(gravity[j]).sqrt()+squares(lever[j]).sqrt()*60<cap
def review(name,r,subset):
    started=perf_counter()
    d,q,h,l,u,g,ex,tstop=setting(name)
    assert d+h<=20 and h>0 and 0<tstop<=60 and d>=0
    end=deg(tstop)
    heavy=weights(80,ex)
    light=(R(0),heavy[1],weights(30,ex)[2])
    for force in (light,heavy,(R(0),H(45),R(0))):
        N=inner(force,r.n)
        assert 0<N<650 and squares(minus(force,times(N,r.n)))<N*N
    assert heavy[1]>weights(30,ex)[1]
    assert r.O[1]+hand[1]<target(u)
    limits=(360,189,54)
    @lru_cache(maxsize=8000)
    def angular(x,y):
        a=directions(r.base,d,q,x,y)
        T=around(a,end)
        # Signs at endpoints suffice along this short monotone arc.
        if not r.O[1]+T(hand)[1]>target(l):return 'stop'
        A=cross(a,hand)
        if not A[1]>0 or not T(A)[1]>0:return 'orientation'
        w=cross(r.n,a)
        for normal in [w,around(a,-end)(w)]:
            if not projection_minimum(r.vertices,normal)+inner(r.correction,normal)>0:return 'approach'
        speed=[cross(z,b) for z,b in zip([times(-1,a),*r.axes[1:]],lever)]
        own=[cross(z,b) for z,b in zip([times(-1,a),*r.axes[1:]],gravity)]
        return a,A,speed,own
    start=continuous(0,end)
    def check(x,y,m):
        w=angular(x,y)
        if type(w)==str:return w
        a,D,speeds,own=w
        t=start
        Y=continuous(target(m[1]),target(m[0]))
        for k in range(9):
            mid=t.mid()
            difference=Y-r.O[1]-around(a,mid)(hand)[1]
            # Formula from the velocity in fixed coordinates.
            derivative=D[1]*t.cos()+cross(a,D)[1]*t.sin()
            if not derivative>0:return 'derivative'
            root=mid+difference/derivative
            assert t.overlaps(root)
            prev=t;t=t.intersection(root)
            if k>=2 and t.rad()>prev.rad()*H('.96'):break
        v=around(a,-t)(r.n)
        j=subset[support_candidates(r.vertices[subset],v)]
        if list(j)!=[TIP]:return 'support'
        if name=='probe':
            # Independent bound on every partial probe, including a 45 N
            # horizontal contact with a separate stand and no weight transfer.
            return [0.]*12
        T=around(a,t);result=[]
        for force in (heavy,light,(R(0),R(0),R(0))):
            for j in (1,0,2):
                effort=inner(T(speeds[j]),force)+T(own[j])[2]
                if not abs(effort)<limits[j]:return 'torque'+str(j)
                result.append(bound(effort))
            moment=plus(cross(T(lever[0]),force),cross(T(gravity[0]),K))
            if not squares(moment)<360**2:return 'total'
            result.append(bound(squares(moment).sqrt()))
        return result
    stack=[((-h,h),(-h,h),(l,u))]
    total=Q(0);counts=Counter();leaves=discard=0
    peak=np.zeros(12)
    while stack:
        p=stack.pop()
        if outside(*p[:2],h):discard+=1
        else:
            y=check(*p)
            if type(y)==str:
                counts[y]+=1
                widths=[(b-a)*z for (a,b),z in zip(p,[5,5,0 if y in ('stop','orientation','approach') else 1])]
                j=widths.index(max(widths))
                if widths[j]<Q(1,10**8) or sum(counts.values())>270000:raise ValueError((name,p,y,counts,leaves))
                bisect(p,j,stack)
                continue
            peak=np.maximum(peak,y);leaves+=1
        total+=(p[0][1]-p[0][0])*(p[1][1]-p[1][0])*(p[2][1]-p[2][0])
    assert total==(2*h)**2*(u-l) and leaves+discard==sum(counts.values())+1
    result=dict(test=name,inputs=FILES[name],cells=leaves,skipped=discard,volume=str(total),splits=dict(counts),
                elapsed=perf_counter()-started,maxima=peak.tolist(),precision=ctx.prec)
    print(name,leaves,discard,counts,round(result['elapsed'],3),flush=True)
    return result
def measure(rows):
    d,q,h,l,u,g,ex,tstop=setting('probe')
    assert l==30 and u==80 and FILES['l'][:3]==FILES['probe'][:3]
    r=Rig();tip=r.lever(TIP)
    out=[]
    def switch(a0,b0,limit,tol):
        a,b=Q(a0),Q(b0)
        assert 30<a<b<80
        tall=deg(limit+tol);small=deg(limit-tol)
        def accept(x,y):
            axis=directions(r.base,d,q,x,y)
            # First-contact angle decreases as size increases.
            y1=r.O[1]+around(axis,tall)(tip)[1]
            y2=r.O[1]+around(axis,small)(tip)[1]
            return y1<target(a) and y2>target(b)
        todo=[((-h,h),(-h,h))];area=Q(0);cnt=skip=0
        while todo:
            x,y=todo.pop()
            if outside(x,y,h):skip+=1
            elif accept(x,y):cnt+=1
            else:
                assert max(x[1]-x[0],y[1]-y[0])>Q('1e-6')
                bisect((x,y),int(y[1]-y[0]>x[1]-x[0]),todo)
                continue
            area+=(x[1]-x[0])*(y[1]-y[0])
        assert area==4*h*h
        return dict(limit=str(limit),tol=str(tol),low_size=str(a),high_size=str(b),cells=cnt,outside=skip)
    for chain,sw,eps in rows:
        assert len(sw)==len(chain)-1 and chain[0]=='l'
        assert Q(FILES[chain[0]][2])==30 and Q(FILES[chain[-1]][3])==80
        y=list(map(Q,sw))
        assert all(x>z for x,z in zip(y,y[1:]))
        cuts=[]
        for left,right,limit in zip(chain,chain[1:],y):
            cuts.append(switch(FILES[right][2],FILES[left][3],limit,Q(eps)))
        out.append(dict(chain=chain,switches=cuts))
    store('sensing_'+str(ctx.prec),out)
    return out
EYE=[('lmno',['52.92','49.55','46.845'],'.15'),('lefgd',['53.36','50.52','48.035','46.34'],'.275')]
def part(names=None):
    r=Rig();data(r)
    p=r.subset(int(os.environ.get('APEX_SUBSET','16')))
    assert TIP in p
    answers=[]
    for key in (names or FILES):answers.append(review(key,r,p))
    store('weights_'+str(ctx.prec),answers)
    return answers
if __name__=='__main__':
    if sys.argv[1:]==['test']:print(measure(EYE))
    else:part(sys.argv[1:])

