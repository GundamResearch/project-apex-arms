"""Standalone review of simultaneous size and load uncertainty."""
from size_ready import *
from bilateral import geometry
from run import check
import size_wall
bits=ctx.prec
import size_sweep
ctx.prec=bits
from itertools import combinations
def quantities():
    r=Rig();data(r)
    from size_ready import lever,gravity
    f=weights(80,'1.025')
    out=[]
    for key in 'lmno':
        d,q,h,l,u,g,ex,stop=setting(key)
        # Exact upper endpoint mass for this stress. Use the centre of the nominal axis.
        a=specified(r.base,d,q)
        goal=target(u);p=R(0);v=deg(stop)
        tip=r.lever(TIP)
        def up(t):return r.O[1]+around(a,t)(tip)[1]
        assert up(p)<goal and up(v)>goal
        for _ in range(48):
            mid=((p+v)/2).mid()
            if up(mid)>goal:v=mid
            elif up(mid)<goal:p=mid
            else:raise ArithmeticError
        T=around(a,p.union(v));ax=T(r.axes[2])
        def stress(z):
            m=plus(cross(T(lever[2]),(R(0),f[1],z)),cross(T(gravity[2]),K))
            return abs(inner(ax,m))
        before=stress(R(0));after=stress(weights(30,'1.025')[2]);full=stress(f[2])
        assert before>54 and after<54 and full<54
        out.append(dict(action=key,k=str(u),horizontal=str(f[1]),wrist_0=str(before),wrist_30=str(after),wrist_80=str(full)))
    store('preload_'+str(ctx.prec),out)
    return out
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
    store('separation_'+str(ctx.prec),result)
    return result
# Upper chains and mutually incompatible observations for the lower bounds.
STUDY=[
 ('0','lmno',[30,48,'63.5',80]),
 ('1','lmno',[30,48,'63.5',80]),
 ('1.5','lefgd',[30,'46.3','58.2','69.4',80]),
 ('3','lrstuo',[30,45,'54.5','63.2',71,80]),
 ('6','',[74])]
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
        jitter=Q(0) if chain=='lmno' else e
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
            test=size_wall.screen(r,which,*pair)
            assert test['excluded'] and test['area']=='1' and not test['pending']
            verified[pair]=test
        print('size error',claim['error'],'minimum',len(claim['actions']) or 'no solution',flush=True)
    store('limits_'+str(ctx.prec),dict(claims=rows,edges=list(verified.values())))
    return rows
def run():
    t=perf_counter();check()
    part()
    quantities()
    measure(EYE)
    spacing()
    prove()
    print('PASS. Size and mass tested independently. %.1f s.'%(perf_counter()-t),flush=True)
if __name__=='__main__':run()
