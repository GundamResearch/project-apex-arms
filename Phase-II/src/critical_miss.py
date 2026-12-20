"""Two rejected designs. Fixed rational points bound separation at actual first contact."""
from pathlib import Path
import sys,os
HERE=Path(__file__).resolve().parent
if not (HERE/'model.py').exists():sys.path.insert(0,str(HERE/'referee'))
from model import *
from positive import projection_minimum,TIP
from verify import store
Q=Fraction
REJECT=[
 ('l','19.9','307.060905','30','225',[2937,23783,42775515,0,57224485,62780470,37219530,0]),
 ('n','8.396568','325.352003','57.345506','207.8',[2935,61683,0,0,100000000,13876667,44680661,41442672])]
def fail():
    rows=[]
    r=Rig()
    d,h=raw()
    r.make_sites(dict(h,pairs=np.array([e[-1] for e in REJECT],'i8')))
    for j,(id,d,q,k,az,site) in enumerate(REJECT):
        p=specified(r.base,d,q)
        v=specified(r.base,Q(d)+90,q)
        w=specified(r.base,90,Q(q)+90)
        ray=plus(times(deg(az).cos(),v),times(deg(az).sin(),w))
        a=plus(times(deg('.1').cos(),p),times(deg('.1').sin(),ray))
        assert squares(a).contains(1) and inner(a,p).overlaps(deg('.1').cos())
        def y(t):return r.O[1]+around(a,t)(r.lever(TIP))[1]
        t=R(0);u=deg(60)
        for v in (t,u):
            assert cross(a,around(a,v)(r.lever(TIP)))[1]>0
        assert y(t)<target(k)<y(u)
        for _ in range(62):
            v=((t+u)/2).mid()
            if y(v)>target(k):u=v
            else:assert y(v)<target(k);t=v
        T=t.union(u)
        for v in (R(0),T):
            z=around(a,-v)(cross(r.n,a))
            assert projection_minimum(r.vertices,z)+inner(r.correction,z)>0
        assert list(support_candidates(r.vertices,around(a,-T)(r.n)))==[TIP]
        aa,bb=r.material(j)
        gap=squares(minus(around(a,T)(aa),bb)).sqrt()*1000
        assert gap<10
        rows.append(dict(action=id,tilt=d,azimuth=q,k=k,error_azimuth=az,material=site,
              stop_deg=str(T/deg(1)),distance_mm=str(gap),upper_nm=ceil(gap*10**6)))
    store('miss_'+str(ctx.prec),rows)
    print([(r['action'],r['upper_nm']) for r in rows])
    return rows
if __name__=='__main__':fail()
