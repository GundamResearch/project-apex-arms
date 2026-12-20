from pathlib import Path
import unittest,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from placement import *
class Design(unittest.TestCase):
    def test_bound(self):
        for k,w in enumerate([BASELINE,*envelope(2,69143)]):
            a=Factorization(basis(w,designs()['log']))
            for mode in ('ordered','local'):
                b=a.bounds(mode)
                for i in [10,37,74]:
                    e=.015*(i%3)
                    l,h=updated(b,i,a.t[i],e)
                    c=a.bounds(mode,extra=((i,a.t[i]-e,a.t[i]+e),))
                    np.testing.assert_allclose(l,c.lower,atol=1e-11)
                    np.testing.assert_allclose(h,c.upper,atol=1e-11)
    def test_maximum(self):
        for k,w in enumerate([BASELINE,*envelope(1,53853485)]):
            s=Factorization(basis(w,designs()['log']))
            b=s.bounds('ordered')
            g=s.slope(*s.inputs(.35+.2*k))
            for i in [1,11,19,34,54,63,87]:
                for e in [0.,.05,.12]:
                    width,point=worst(b,i,s.s,(g.a,g.b,g.weights[None,:]),e)
                    p,q=conditional(b,i,s.s,g,point[0],e)
                    self.assertAlmostEqual(width[0],q-p,places=12)
                    x=np.linspace(b.lower[i]-e,b.upper[i]+e,512)
                    L=np.maximum(b.lower,x[:,None]-e-b.D[:-1,i])
                    H=np.minimum(b.upper,x[:,None]+e+b.D[i,:-1])
                    y=(g.value(s.s,L)-g.value(s.s,H)).max()
                    assert -1.e-10<=width[0]-y<=.002
    def test_inverse(self):
        s=Factorization(basis(BASELINE,designs()['log']))
        b=s.bounds()
        for x in [-.45,.18]:
            u,v,_=s.mv([x,0.,0.])
            for i in [2,17,74]:
                for t in [b.lower[i],b.upper[i],s.t[i]]:
                    z=shifted(t,u[0])*shifted(s.s[i]-t,v[0])
                    self.assertAlmostEqual(invert(s.s[i],z,u[0],v[0]),t,places=11)
if __name__=='__main__':unittest.main()
