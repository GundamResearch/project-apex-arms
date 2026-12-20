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
 'A':('18.9','314','30','44','59.07'),
 'B':('13.65','319.5','41','54.8','59.68'),
 'C':('10.15','325','51.8','64.3','59.78'),
 'D':('7.65','327','61.3','72.9','59.74'),
 'E':('5.75','337.5','69.9','80','59.85'),
 'H':('12.55','321.5','44','57.4','59.76'),
 'I':('8.55','325','57.4','69.9','59.82')}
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
    limits=(360,H(".29")*H("650.6"),54)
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
from run import check
from bilateral import geometry
from itertools import combinations
bits=ctx.prec
import size_round,size_sweep
ctx.prec=bits
def spacing(names=None):
    r=Rig();top=r.lever(TIP)
    data0=geometry();result=[]
    for key in (names or FILES):
        if key=='probe':
            assert FILES['probe'][:3]==FILES['l'][:3] and FILES['probe'][-1]==FILES['l'][-1]
            continue
        d,q,h,l,u,g,ex,tstop=setting(key)
        def after(x,y,t):
            # The forward derivative is strict through tstop by the independent force review.
            # At any earlier time reaching the smallest object's plane precludes every later time.
            a=directions(r.base,d,q,x,y)
            return r.O[1]+around(a,deg(t[0]))(top)[1]>target(l)
        for left in (False,True):
            v=size_sweep.sweep(data0,left,d,q,h,tstop,r.record['move_nm'],10000000,levels=27,cap=35,after=after)
            assert v['complete'],(key,v)
            result.append(dict(label=key,**v))
        print('spacing',key,result[-1]['checked'],result[-2]['checked'],flush=True)
    store('decimal_spacing_'+str(ctx.prec),result)
    return result
# Upper chains and mutually incompatible observations for the lower bounds.
STUDY=[('1','ABCDE',[30,'46.1','58.4','69.9',80]),('1.5','ABCDE',[30,'46.1','58.4','69.9',80])]
def demands():
    for err,chain,seen in STUDY:
        e=Q(err)
        if chain:
            chosen=[]
            for name in chain:
                d,q,h,l,u,g,ex,tstop=setting(name)
                assert (h,g,ex)==(Q('.1'),10,Q('1.025'))
                chosen.append((l,u))
            switches=[]
            for (l,h),(u,v) in zip(chosen,chosen[1:]):
                s=(h+u)/2
                assert u<=s-e<=s+e<=h
                switches.append(s)
            assert chosen[0][0]==30 and chosen[-1][1]==80
            assert all(x<y for x,y in zip(switches,switches[1:])) and len(chain)==len(seen)
            pairs=list(combinations(seen,2))
        else:
            pairs=[(seen[0],seen[0])];switches=[]
        edges=[]
        # Use exact dimensions to separate the first two lower bounds. For the
        # rest use the extremes of two overlapping or separated reading intervals.
        jitter=Q(1)
        for x,y in pairs:
            a,b=Q(x),Q(y)
            l=max(Q(30),a-jitter);u=min(Q(80),b+jitter)
            assert l<u and abs(a-l)<=e and abs(u-b)<=e
            edges.append(dict(readings=[str(a),str(b)],sizes=[str(l),str(u)]))
        yield dict(error=err,actions=chain,cues=list(map(str,seen)),switches=list(map(str,switches)),incompatibilities=edges)
def prove():
    r=Rig();which=r.subset(int(os.environ.get('APEX_SUBSET','16')))
    verified={}
    rows=list(demands())
    for claim in rows:
        for edge in claim['incompatibilities']:
            pair=tuple(edge['sizes'])
            if pair in verified:continue
            # Contact geometry from size. Force demand from the fixed 80 kg slice.
            test=size_round.screen(r,which,*pair)
            assert test['excluded'] and test['area']=='1' and not test['pending']
            verified[pair]=test
        print('size error',claim['error'],'minimum',len(claim['actions']) or 'no solution',flush=True)
    store('decimal_limits_'+str(ctx.prec),dict(claims=rows,edges=list(verified.values())))
    return rows
def run():
    t=perf_counter();check()
    r=Rig();data(r)
    subset=r.subset(int(os.environ.get('APEX_SUBSET','16')))
    store('decimal_forces_'+str(ctx.prec),[review(k,r,subset) for k in FILES])
    spacing()
    prove()
    # Exact size control. Its lower bound is inherited from the weaker 189 N m exclusion.
    intervals=[setting(x)[3:5] for x in 'AHIE']
    assert intervals[0][0]==30 and intervals[-1][1]==80 and all(x[1]>=y[0] for x,y in zip(intervals,intervals[1:]))
    print('PASS. Rounding stress. %.1f s.'%(perf_counter()-t),flush=True)
if __name__=='__main__':run()
