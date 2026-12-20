"""CN3b. Endogenous height on the ellipsoid. No need to assume 2 degrees."""
from uniform_pair import *
from decimal import Decimal
def minima():
    # The denominator and each numerator of this normalized mass law are
    # affine in the transfer. Strictly positive over the end cases. The ratio
    # has no interior extremum outside the endpoint range.
    mass=ip(ref(0)[-1],'1e-8')
    a,b=wh.anatomy('basis')[0][:2]
    result={}
    for s in [-70,70]:
        x=1-s/(1000*wh.norm(a))
        y=1+s/(1000*wh.norm(b))
        w=(mass[0]*x,mass[1]*y,mass[2])
        assert all(v>0 for v in w)
        m=mul(sum(mass)/sum(w),w)
        assert m[1]>val('.43') and m[2]>val('1.14')
        for u,v in zip(m,ref(s)[-1]):assert u.contains(A(float(v)))
        result[str(s)]=[bound_text(j) for j in m]
    fz=val('9.80665')*40
    a=rad(20)
    required=fz/(a.cos()-a.sin())
    assert required>650
    return dict(masses=result,w_min=['.43','1.14'],force_at_20=bound_text(required))
class Height(Allocation):
    def __init__(self,lo='0',hi='20',fore='.43',hand='1.14',**kw):
        super().__init__(gamma=lo,**kw)
        g,h=rad(lo),rad(hi)
        assert 0<=g and g<h and h<rad(21)
        p=self.p;assert p.params['mu']=='1'
        q=interval(g,h)
        p.n=(A(0),q.cos(),-q.sin())
        r=wh.radius(80)
        # The pose with less downward normal needs no more squeeze than
        # any actual angle in this band. Only use it if d tau / d Fy < 0.
        p.large=interval(p.large,-r/(1+(val('.7')*h.tan())**2).sqrt())
        D=witness_centres()[1]
        def t(j):return mul(p.G,add(mul(val(fore),D[j]),mul(val(hand),D[j+1])))
        self.start=t(0)
        self.change=add(t(2),neg(self.start))
        self.controls.update(gamma_upper=hi,fore_min=fore,hand_min=hand)
    @lru_cache(maxsize=8192)
    def move(self,u,i0):
        p=copy(super().move(u,i0))
        s=(self.box(3,u)+70)/140
        p.tissue=add(self.start,mul(s,self.change))
        return p
    def prove(self,*args,**kw):
        r=super().prove(*args,**kw)
        super().move.cache_clear()
        return r
if __name__=='__main__':
    print(minima())
    for a,b in [(0,20),(0,5),(0,1),(1,3),(3,8),(8,20)]:
        r,x=Height(str(a),str(b)).prove()
        print('band',a,b,r['nodes'],r['depth'],r['seconds'],len(r['miss']),str(r['miss'])[:110],flush=True)