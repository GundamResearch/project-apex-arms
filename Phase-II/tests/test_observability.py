"""Regression checks for the matched-rate and design claims. No native compiler required."""
import unittest
import numpy as np
from scipy.special import expit,logit
from io_apex import *
from probes import nodes,r,interval,kernel,atoms,value,explicit,law,slopes
from precision import best,one,optimum
from repeated import law as matched,panel,D,width
from dependence import Pair,PathLaw,Factorization,basis,BASELINE,designs,integrate
from hidden import Hidden
from sampling import coefficients,Elliptic
from joint_design import divided,magnitudes,enclosure,realize
class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=Factorization(basis(BASELINE,designs()['log']))
        cls.path=PathLaw(BASELINE)
    def test_odd_panels(self):
        for n in [2,3,5,9,16]:
            x,y=matched(n)
            curves=[panel(n,p,q)[1]@w for w,p,q in [x.T,y.T]]
            np.testing.assert_allclose(*curves,atol=5.e-14)
            self.assertAlmostEqual(abs(D(x)-D(y)),width(n),places=13)
    def test_independent_mixtures(self):
        for d in [np.array([]),np.array([.2]),np.array([.5,1.,-1.6]),np.array([-1.,.13,-.23,2.3])]:
            for P in [.12,.5,.84]:
                it,w,bias=coefficients(d,P)
                for sign in [-1.,1.]:
                    p,t=atoms(P,nodes(d),sign)
                    rates=explicit(p,t,d)
                    np.testing.assert_allclose(rates,expit(logit(P)+d/2),atol=2.e-12)
                    theta=(p*(1.-p))@t/(P*(1-P))
                    self.assertAlmostEqual(abs(theta-it-w@(rates-P)),bias,places=10)
    def test_imprecise(self):
        for eps in [0.,.01,.2,2.5]:
            for d in [.03,.55,2.5]:
                self.assertAlmostEqual(one(d,eps),best([d],eps,True)[0],places=10)
                self.assertAlmostEqual(one(d,eps,2),best([d,-d],eps,True)[0],places=10)
            if eps>0:
                self.assertAlmostEqual(optimum(eps)[1],np.sqrt(-np.expm1(-2*eps)),places=11)
    def test_hidden_body(self):
        q=self.a
        h1=Hidden(.25,0.)
        h2=Hidden(0.,.25)
        x=np.array([[0.,0.,0.],[.1,.04,-.03]])
        v=h1.full(q,x);w=h2.full(q,x)
        np.testing.assert_allclose(v[0],w[0],atol=1.e-13)
        self.assertGreater(abs(v[1]-w[1]).max(),1.e-3)
        self.assertTrue(h2.slope(q,.735)<0.<h1.slope(q,.735))
    def test_same_size_curve(self):
        a=self.a;p=self.path
        p.audit(a)
        extra=[(.31,-.1),(-.65,.31),(0.,.24)]
        for ex in [[],extra]:
            model=Pair(a,p,ex)
            z=model.audit(ex)
            self.assertLess(z['match'],2.e-14)
            v=np.linspace(-3,3,187)
            _,_,_,contrast=model.joint(p.F(v),v)
            self.assertLess(abs(contrast).max(),3.e-13)
            x,y,h,g=model.partial()
            self.assertGreater(h.min(),0.)
            np.testing.assert_allclose(g,h*p.s,atol=1.e-14)
            self.assertGreater(model.joint(np.array([.6]),np.array([.26]))[3].max(),0.)
    def test_bridge(self):
        for p in [.1,.5,.96]:
            z=integrate(self.path,p,'q')
            self.assertAlmostEqual(z['mass'],1.,places=11)
            self.assertLess(z['err'],2.e-12)
    def test_orientation(self):
        for n in [1,3,5,9]:
            e=Elliptic(2.)
            d=e.shifts(n)
            w=e.spectral(n)
            x=np.cos(np.arange(n+1)*np.pi/n)
            self.assertAlmostEqual(w@x,e.omega/(4.*e.r),places=12)
            self.assertTrue(d[0]>0.>d[-1])
    def test_bound(self):
        for a,b in [(0.,1.),(-1.,1.),(.7,-1.)]:
            for t in [.18*np.array([1.]),.36*np.array([.5,1.]),.2*np.array([.3,.8,1.])]:
                lo,hi=enclosure(a,b,t)
                for x in [0.,.123,.75,1.]:
                    for y in [.1,.5,1.]:
                        u=(2*x-1.)*a;v=(2*y-1.)*b
                        f=lambda z:(1.+a*z)*(1.+b*z)/((1.+u*z)*(1.+v*z))
                        bias=magnitudes(t)@((f(t)-f(-t))/(2.*t))-(a+b-u-v)
                        self.assertTrue(lo<bias<hi)
        for uv in [(0.,.2),(-.2,0.),(-.12,.2),(.2,-.2)]:
            data=realize(self.a,0,*uv)
            self.assertEqual(data['found'],1)
            self.assertLess(data['err'],1.e-12)
if __name__=='__main__':unittest.main()
