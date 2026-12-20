"""Independent calculations for S and T. Only synthetic ecological parameters vary."""
import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from identified import *
from decompose_trial import build,Choice
from scipy.optimize import brentq
class BoundsTests(unittest.TestCase):
    def test_closed_form_one_defence(self):
        # Exact recurrences for a single defence bin. No graph routine involved.
        for grid in [2,3,5,11,21]:
            v=np.linspace(-1.,1.,grid)
            y=np.logaddexp(0.,-2*v)
            s=y+np.logaddexp(0.,1.7*v)
            b=network(s[:,None],y[:,None])
            z=np.maximum(0.,s[:-1]-s[1:])
            low=np.r_[np.cumsum(z[::-1])[::-1],0.]
            high=s[0]-np.r_[0.,np.cumsum(z)]
            np.testing.assert_allclose(b.lower,low,atol=1e-14)
            np.testing.assert_allclose(b.upper,high,atol=1e-14)
    def test_linear_programs(self):
        s=Factorization(basis(BASELINE,designs()['ends']))
        for prior in CONSTRAINTS:
            error,n=verify_lp(s.bounds(prior),True)
            self.assertLess(error,1.e-11)
    def test_one_unknown(self):
        # Inversion by root of the off-reference probability.
        x=Factorization(basis(BASELINE,designs()['log']))
        for scale in [.72,1.28]:
            a,b,_=x.mv([np.log(scale),0,0])
            val=shifted(x.t,a)*shifted(x.s-x.t,b)
            assert a[0]*b[0]<0.
            q=np.array([brentq(lambda v:shifted(v,a[0])*shifted(s-v,b[0])-p,0.,s) for p,s in zip(val,x.s)])
            np.testing.assert_allclose(q,x.t,atol=2e-12)
    def test_analytic_tangent(self):
        for w in [BASELINE,*envelope(3,9307462)]:
            s=Factorization(basis(w,designs()['log']))
            deriv=s.derivative(step=3.e-6)
            ana=mass_tangent(s)
            np.testing.assert_allclose(ana[:5],deriv[:5],atol=3.e-7)
            for f in [.35,.735,.93]:
                z,a,b=s.verify(s.bounds('local'),*s.inputs(f))
                self.assertLess(z,2.e-6);self.assertLess(max(a,b),1.e-12)
    def test_all_equivalent(self):
        # Use identical pressure, availability, weight and resource-only update at the reference.
        from individual import expected
        w=replace(BASELINE,tail=.035)
        for style in ['ends','log']:
            original,s,t=build(w,style,Choice())
            m=original.m
            n=23;ref=np.zeros((n,3))
            stock=np.random.default_rng(83).uniform(.01,.15,s.n).reshape(m.m.G,-1)
            food=m.m.K(.2)
            rate,R1=expected(w,(ref,stock),m.evaluate(ref),(100,m.m),food)
            for bound in ('ordered','label','local'):
                for sign in ('up','down'):
                    alt,a,y=build(w,style,Choice(bound,sign))
                    W,R=expected(w,(ref,stock),alt.m.evaluate(ref),(100,m.m),food)
                    np.testing.assert_allclose(W,rate,rtol=1.e-13)
                    np.testing.assert_allclose(R,R1,rtol=1.e-13)
    def test_defence(self):
        a=Factorization(basis(BASELINE,designs()['log']))
        for b in (a.bounds('ordered'),a.bounds('label'),a.bounds('local')):
            for val in (b.lower,b.upper):
                p=np.exp(-val).reshape(11,8);q=np.exp(val-a.s).reshape(11,8)
                self.assertLess(np.max(np.diff(q,axis=0)),1.e-12)
                self.assertGreater(np.min(np.diff(p,axis=0)),-1.e-12)
                self.assertLess(np.max(np.diff(p,axis=1)),1.e-12)
                self.assertLess(np.max(np.diff(q,axis=1)),1.e-12)
                np.testing.assert_allclose((p*q).ravel(),a.V,rtol=1.e-12)
if __name__=='__main__':unittest.main()
