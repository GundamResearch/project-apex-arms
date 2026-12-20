import unittest
from information_trial import *
from placement import invert
class TestSignal(unittest.TestCase):
    def setUp(self):
        self.a=Factorization(basis(BASELINE,designs()['log']))
    def test_inverse(self):
        a=self.a
        for u,v in ((-1.2,.7),(.036,-.057)):
            for t in [a.t,a.s*.9,a.s*.08]:
                p=log_prob(a.s,t,u,v)
                np.testing.assert_allclose(inverse(a.s,u,v,p),t,rtol=0.,atol=3.e-13)
                np.testing.assert_allclose([invert(s,o,u,v) for s,o in zip(a.s,np.exp(p))],t,atol=3.e-12)
    def test_tube(self):
        a=self.a;b=a.bounds('local')
        U,V,_=body_band(a,.05)
        for s in [0.,.001,.01,.5]:
            L,H=bands(a,b,U,V,s)
            l=np.zeros_like(L);h=a.s
            for u,v in zip(U,V):
                c=log_prob(a.s,a.t,u,v)
                l=np.maximum(l,inverse(a.s,u,v,c+np.sign(v)*s))
                h=np.minimum(h,inverse(a.s,u,v,c-np.sign(v)*s))
            b0=a.bounds('local',extra=list(zip(range(a.n),l,h)))
            np.testing.assert_allclose(L,b0.lower,rtol=0.,atol=5.e-13)
            np.testing.assert_allclose(H,b0.upper,rtol=0.,atol=5.e-13)
            if s==0.:np.testing.assert_allclose(L,a.t,atol=2.e-13)
            x=np.linspace(np.log(.95),np.log(1.05),41)
            u,v,_=a.mv(x[:,None]*np.eye(3)[0])
            for t in (L,H):
                d=log_prob(a.s,t,u[:,None],v[:,None])-log_prob(a.s,a.t,u[:,None],v[:,None])
                self.assertTrue(abs(d).max()<=s+1.e-12)
    def test_finite(self):
        for n,p,q in [(5,.1,.9),(34,.47,.63),(89,.86456,.95991),(2911,.731,.755)]:
            r=np.arange(n+1)
            e=.5*np.minimum(binom.pmf(r,n,p),binom.pmf(r,n,q)).sum()
            self.assertAlmostEqual(e,bayes(n,p,q),places=12)
            k=enough(p,q);self.assertLessEqual(bayes(k,p,q),.05)
            self.assertGreater(bayes(k-1,p,q),.05)
    def test_gradient_zero(self):
        a=self.a;b=a.bounds('local')
        U,V,_=body_band(a,.10)
        _,s,_,n=collect_shapes(a.m)
        r=required_radius(a,b,U,V,s,n);f=group_grad(a,s,n)[0]
        self.assertTrue(any(np.isfinite(r)))
        for i in np.where(np.isfinite(r))[0]:
            L,H=bands(a,b,U,V,r[i]);g=f(H if f(a.t)[i]>0 else L)[i]
            self.assertLess(abs(g),3.e-9)
if __name__=='__main__':unittest.main()