"""Automatic differentiation control for the critical elbow bound in the manuscript.
This control shares geometric data and contact screening with critical_dual.
The local root, rotation, and derivatives are computed by a different formula.
"""
from critical_dual import *
import critical_dual as cd
from itertools import combinations
class D:
    __slots__='v','p','q'
    def __init__(self,v,p=0,q=0):
        self.v=H(v);self.p=H(p);self.q=H(q)
    def __add__(a,b):
        if not isinstance(b,D):return D(a.v+H(b),a.p,a.q)
        return D(a.v+b.v,a.p+b.p,a.q+b.q)
    __radd__=__add__
    def __sub__(a,b):return a+(-b)
    def __rsub__(a,b):return -a+b
    def __neg__(a):return D(-a.v,-a.p,-a.q)
    def __mul__(a,b):
        if not isinstance(b,D):return D(a.v*H(b),a.p*H(b),a.q*H(b))
        return D(a.v*b.v,a.v*b.p+a.p*b.v,a.v*b.q+a.q*b.v)
    __rmul__=__mul__
    def __truediv__(a,b):
        if not isinstance(b,D):b=D(b)
        assert not b.v.contains(0)
        w=a.v/b.v
        return D(w,(a.p-w*b.p)/b.v,(a.q-w*b.q)/b.v)
    def root(a):
        z=a.v.sqrt()
        return D(z,a.p/(2*z),a.q/(2*z))
    def sin(a):return D(a.v.sin(),a.p*a.v.cos(),a.q*a.v.cos())
    def cos(a):return D(a.v.cos(),-a.p*a.v.sin(),-a.q*a.v.sin())
    def output(a):return a.v,a.p,a.q
def vec(v):return tuple(D(i) for i in v)
class Auto(Jet):
    def component(self,x,j):
        # Differentiate the axis from scratch in radians.
        d=D(deg(x[0]),1,0);q=D(deg(x[1]),0,1)
        u,m,n=[vec(v) for v in self.r.base]
        tangent=plus(times(q.cos(),m),times(q.sin(),n))
        center=plus(times(d.cos(),u),times(d.sin(),tangent))
        orthog=minus(times(d.cos(),tangent),times(d.sin(),u))
        side=cross(center,orthog)
        w=D(deg(self.phi[j]))
        small=D(deg('.1'))
        a=plus(times(small.cos(),center),times(small.sin(),plus(times(w.cos(),orthog),times(w.sin(),side))))
        v=vec(self.tip);av=cross(a,v)
        if j==0:
            s=D(deg(60).sin());c=D(1)-D(deg(60).cos())
        else:
            second=cross(a,av)[1]
            arm=av[1]
            delta=D(self.g1 if j==1 else self.g0)-v[1]
            # y - y(0) = 2t(arm + t*second)/(1+t²) for t = tan(theta/2).
            discr=arm*arm+delta*(second*2-delta)
            if not (second.v>0 and arm.v>0 and delta.v>0 and discr.v>0):return
            t=delta/(arm+discr.root())
            s=t*2/(1+t*t)
            c=t*s
        def spin(z):
            W=cross(a,z)
            return plus(z,plus(times(s,W),times(c,cross(a,W))))
        if j==0:
            z=spin(v)
            if not (av[1].v>0 and cross(a,z)[1].v>0):return
            return (z[1]-self.g0).output()
        if j==1:
            rate=spin(vec(self.vel))
            effort=inner(rate,vec(self.f.F))+spin(vec(self.grav))[2]
            if rate[1].v>0:return (D(LIMIT)-effort).output()
            if rate[1].v<0:return (D(LIMIT)+effort).output()
            return
        delta=minus(spin(vec(self.mat[0])),vec(self.mat[1]))
        return (squares(delta)-self.f.distance2).output()
def audit():
    assert LIMIT=='188.830'
    from run import check
    check()
    r=extended();pts=r.subset(int(os.getenv('APEX_SUBSET','16')))
    # Keep the same logical tests with a different derivative implementation
    # and a different switch depth for the decision to call it.
    keep=cd.Jet
    try:
        cd.Jet=Auto
        rows=[certificate(r,pts,i,j,threshold=14) for i,j in combinations(range(5),2)]
    finally:cd.Jet=keep
    store('critical_cross_'+str(ctx.prec),rows)
    print('PASS. Automatic first derivatives, all ten pairs.')
if __name__=='__main__':audit()
