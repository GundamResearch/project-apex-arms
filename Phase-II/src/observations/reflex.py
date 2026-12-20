"""Messages from the body. Direct stopping tests, rational switches, swept mesh replay."""
from caps import *
from bilateral import geometry
precision=ctx.prec
import cap_geometry as cg
ctx.prec=precision
def sensor():
    d,q,h,l,u,g,ex,stop=map(Q,FILES['probe'])
    assert (l,u)==(30,80)
    r=Rig();data(r)
    top=r.lever(TIP)
    angle=Q('46.45');error=Q('.25')
    assert FILES['small'][:4]==FILES['probe'][:4] and FILES['small'][5:]==FILES['probe'][5:]
    assert Q(FILES['small'][4])==73 and Q(FILES['large'][3])==70
    Fy=H('45');Fz=H(80)*H('9.80665')/20
    assert Fy>weights(8,'1.025')[1] and Fy*Fy+Fz*Fz<60**2
    # As vertical demand increases from 0 to Fz, normal force falls
    # and tangent grows. This tests even the supported 0% trial.
    assert Fy*deg(2).cos()-Fz*deg(2).sin()>Fy*deg(2).sin()+Fz*deg(2).cos()
    def accept(x,y):
        # First contact is monotone by the full arc derivative checks in caps.py.
        # Evaluate physical height along Y at two fixed angles without solving for time.
        a=directions(r.base,d,q,x,y)
        p=r.O[1]+around(a,deg(angle+error))(top)[1]
        z=r.O[1]+around(a,deg(angle-error))(top)[1]
        return p<target(70) and z>target(73)
    stack=[((-h,h),(-h,h))]
    checked=skipped=0;S=Q(0)
    while stack:
        x,y=stack.pop()
        if outside(x,y,h):skipped+=1
        elif not accept(x,y):
            assert max(x[1]-x[0],y[1]-y[0])>Q(1,10**6)
            bisect((x,y),int(y[1]-y[0]>x[1]-x[0]),stack)
            continue
        else:checked+=1
        S+=(x[1]-x[0])*(y[1]-y[0])
    assert S==(2*h)**2
    uncertainty=Q(3,143)
    assert Q(70)/(1-uncertainty)==Q(73)/(1+uncertainty)
    z=dict(angle=str(angle),sufficient_error=str(error),area=str(S),checked=checked,skipped=skipped,
           probe_N=45,ambiguity=str(uncertainty))
    print('contact',z,flush=True)
    return z
def bilateral():
    mesh=geometry();out={}
    for key,spec in FILES.items():
        if key=='probe':
            assert spec[:4]+spec[5:]==FILES['small'][:4]+FILES['small'][5:]
            out[key]=dict(shared='small')
            continue
        d,q,h,l,u,g,ex,tstop=map(Q,spec)
        pad=10**6*g
        assert pad.denominator==1
        report=[cg.sweep(mesh,side,d,q,h,tstop,raw()[0]['move_nm'],int(pad),levels=29,cap=25) for side in (False,True)]
        assert all(x['complete'] for x in report),(key,report)
        out[key]=report
        print('bilateral',key,sum(x['checked'] for x in report),flush=True)
    store('both_'+str(ctx.prec),out)
def controls():
    rows=[]
    for keys,*z in POLICIES:
        e,h,g,r=map(Q,z)
        margin=[]
        right=Q(30)-e
        for key in keys.split():
            d,q,w,l,u,b,f,s=map(Q,FILES[key])
            assert w>=h and b>=g and f>=r
            left=l+e if l>30 else Q(30)-e
            assert left<=right
            margin.append(str((left+right)/2))
            right=u-e if u<80 else Q(80)+e
        assert right==80+e and all(a<b for a,b in zip(list(map(Q,margin)),list(map(Q,margin))[1:]))
        assert all(Q(30)<Q(t)<Q(80) for t in margin[1:])
        rows.append(dict(policy=keys,switches=margin[1:],conditions=z))
    return rows
def checks():
    p=controls()
    print('Certified menus',len(p),flush=True)
    store('sensor_'+str(ctx.prec),dict(alert=sensor(),controls=p))
if __name__=='__main__':
    checks()
    bilateral()
