"""Portable positive checks by bisection and exact bounded projections.
Independent of the application solver. Static hold and one-sided approach
at every mass. Body sweep and shoulder separation have separate tests.
"""
from verify import store
from model import *
from time import perf_counter
TIP=13278
ACTIONS={
 'light':('20','307','30','74.2','1.025','10.01'),
 'bridge':('7.25','330','62','79','1.025','10.01'),
 'connector':('6.25','334.5','67','79.8','1.025','10.01'),
 'heavy':('6','336','67.8','80','1.025','10.01'),
 'room':('6','330','67','80','1.025','9.89'),
 'nine':('7.5','302','62','80','1.025','9'),
 'relax':('6.625','334','65','80','1.001','10'),
 'fine':('20','309','30','74','1.025','10.14'),
 'step':('7.25','331','62','79','1.025','10.065'),
 'chain':('6.25','338.5','67','79.8','1.025','10.1'),
 'last':('6','336.5','67.8','80','1.025','10.03'),
 'terminal':('6','336','67.625','80','1.025','10.01')}
def projection_minimum(points,direction):
    # lower bound over every vertex of the original cloud
    L=10**10
    a=np.array([floor(x*L) for x in direction],'i8')
    b=np.array([ceil(x*L) for x in direction],'i8')
    assert max(abs(a).max(),abs(b).max())<=3*L and abs(points).max()<10**6
    z=np.maximum(0,points)@a+np.minimum(0,points)@b
    return R(int(z.min()))/(10**6*L)
def upper_abs(x):return float(abs(x).upper())
def check(r,spec):
    tilt,az,lo,hi,reserve,mm=spec
    a=specified(r.base,tilt,az)
    v=r.lever(TIP)
    # Position along Y is strictly increasing. Prove by derivatives at the
    # ends. At intermediates it is the positive sine interpolation of those ends.
    @lru_cache
    def root(m):
        g=target(m)
        def test(u):
            L=r.O[1]+around(a,u)(v)[1]
            return 0 if L.overlaps(g) else 1 if L>g else -1
        x=R(0);y=deg(60)
        assert test(x)<0 and test(y)>0
        # Use a scalar bisection on y of the material point instead of the
        # analytical inverse used by CN2. Comparisons are interval-decided.
        for _ in range(40):
            mid=((x+y)/2).mid()
            q=test(mid)
            if q>0:y=mid
            elif q<0:x=mid
            else:raise ArithmeticError(m)
        return x.union(y)
    for t in [R(0),deg(60)]:
        assert cross(a,around(a,t)(v))[1]>0
    tmax=root(Fraction(lo))
    assert tmax<deg(60)
    # All material points strictly advance along the contact-plane normal.
    for t in [R(0),tmax]:
        q=around(a,-t)(cross(r.n,a))
        assert projection_minimum(r.vertices,q)+inner(r.correction,q)>0
    lever=[minus(plus(r.O,v),j) for j in r.J]
    U=[times(-1,a),*r.axes[1:]]
    G=[r.selfgravity(j) for j in range(3)]
    def cell(first,last):
        t=root(first).union(root(last))
        # Convex support plane of the hard hand. The one vertex is also
        # the actual point of incidence with the presented ellipsoid.
        z=support_candidates(r.vertices,around(a,-t)(r.n))
        if list(z)!=[TIP]:return None
        m=continuous(first,last)
        f=weights(1,reserve)
        n=inner(f,r.n)
        tangent=minus(f,times(n,r.n))
        if not 0<n*m<650 or not squares(tangent)<n*n:return None
        T=around(a,t)
        L=[]
        for j,X in enumerate(lever):
            # Virtual work evaluated in pre-rotation coordinates.
            e=cross(U[j],X)
            load=inner(T(e),f)*m
            own=T(cross(U[j],G[j]))[2]
            L.append(abs(load+own))
        moment=plus(times(m,cross(T(lever[0]),f)),cross(T(G[0]),K))
        if not squares(moment)<360**2:return None
        if any(not w<u for w,u in zip(L,(360,189,54))):return None
        return [upper_abs(v) for v in (*L,n*m,squares(moment).sqrt())]
    steps=[(Fraction(lo),Fraction(hi),0)]
    coverage=Fraction(0);count=0;peak=np.zeros(5);depth=0
    while steps:
        start,end,k=steps.pop()
        depth=max(k,depth)
        out=cell(start,end)
        if out is None:
            if k>=24 or count>5000:raise ArithmeticError((spec,start,end,k))
            middle=(start+end)/2
            steps.extend([(start,middle,k+1),(middle,end,k+1)])
        else:
            coverage+=end-start;count+=1
            peak=np.maximum(peak,out)
    assert coverage==Fraction(hi)-Fraction(lo)
    return dict(spec=spec,steps=count,depth=depth,rotation_deg_upper_micro=ceil(tmax*180*10**6/R.pi()),
        kg_width=str(coverage),limits=peak.tolist())
def test(names=()):
    r=Rig();a={};start=perf_counter()
    for name,w in ACTIONS.items():
        if names and name not in names:continue
        q=check(r,w)
        print(name,q['steps'],q['depth'],q['rotation_deg_upper_micro'],q['limits'][1],flush=True)
        a[name]=q
    assert len(a)
    store('positive_'+str(ctx.prec),dict(seconds=perf_counter()-start,precision=ctx.prec,actions=a))
if __name__=='__main__':test(sys.argv[1:])
