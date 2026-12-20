"""Unmeasured mass sensitivity at fixed effort limits. Run after critical_ready and round_ready."""
import critical_dual as cd,threshold_negative as tn
from critical_dual import *
from itertools import combinations
from verify import DEST
def inspect_gravity():
    r=Rig()
    own=[squares(r.selfgravity(j)).sqrt() for j in range(3)]
    assert all(a<b for a,b in zip(own,[14,H('4.67'),H('1.48')]))
    # Price of added inertia-free supported mass in the illustrative D command.
    n=specified(r.base,6,336)
    y0=r.lever(TIP);l=R(0);u=deg(60)
    def y(t):return r.O[1]+around(n,t)(y0)[1]
    assert y(l)<target(80)<y(u)
    for _ in range(62):
        m=((l+u)/2).mid()
        if y(m)>target(80):u=m
        else:assert y(m)<target(80);l=m
    T=around(n,l.union(u))
    tau=inner(T(cross(r.axes[1],minus(plus(r.O,y0),r.J[1]))),weights(80,'1.025'))
    grav=T(cross(r.axes[1],r.selfgravity(1)))[2]
    assert tau<0 and grav<0 and tau+grav>-189
    extra=(-189-tau)/grav-1
    assert H('.01518')<extra<H('.01519')
    return dict(Nm_upper=list(map(str,own)),illustration_80=dict(load=str(tau),self=str(grav),relative_extra=str(extra)))
def check_support():
    out=[]
    for key,names,cap,d in [('critical','lmno','188.837','.034'),('decimal','ABCDE','188.674','.068')]:
        # Margins for other joints are broad. The fine elbow bound is the
        # exact comparison in the original interval tests, not a rounded value.
        rows=json.loads((DEST/(key+'_forces_'+str(ctx.prec)+'.json')).read_text('utf-8'))
        a=np.asarray([k['maxima'] for k in rows if k['test'] in names])
        assert a.shape==(len(names),12) and set(v['test'] for v in rows)>=set(names)
        mx=a.reshape(-1,4).max(0)
        assert np.all(mx<[float(cap)+1.e-9,330.,53.45,337.])
        # Outputs are a binary64 conversion of upper bounds. Leave >0.04 N m slack.
        upper=list(map(Q,[cap,331,'53.5',338]))
        beta=Q(d)
        bumped=[v+beta*Q(q) for v,q in zip(upper,['4.67',14,'1.48',14])]
        assert all(a<b for a,b in zip(bumped,[189,360,54,360]))
        out.append(dict(menu=names,allowed_extra=d,bounds=list(map(str,bumped)),initial=mx.tolist()))
    return out
def block(delta='.050'):
    assert H(delta)>0
    r=extended()
    r.mass=[v*(1+H(delta)) for v in r.mass]
    p=r.subset(int(os.getenv('APEX_SUBSET','16')))
    b,c=tn.LIMIT,cd.LIMIT
    try:
        tn.LIMIT=cd.LIMIT='189'
        out=[certificate(r,p,i,j) for i,j in combinations(range(5),2)]
        assert len(out)==10 and all(z['effort']=='189' for z in out)
        return out
    finally:tn.LIMIT=b;cd.LIMIT=c
def run():
    r=inspect_gravity()
    if 'only' not in sys.argv:r['support']=check_support()
    r['extra_limit']='.05'
    r['block']=block()
    if 'only' not in sys.argv:store('mass_'+str(ctx.prec),r)
    print('PASS. Relative mass sensitivity.',r['illustration_80'])
if __name__=='__main__':run()
