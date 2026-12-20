import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from sizes import *
class PreySizes(unittest.TestCase):
    def test_original(self):
        w=BASELINE
        grid=Box(9,6,7,5,-1.5,1.2,.3,.2)
        for n in (2,3,11):
            spec=Support(tuple(M0*np.geomspace(w.agile_mass,w.large_mass,n)))
            a=Sizes(w,spec,grid)
            b=Population(w,grid,Food() if n==2 else Food(n,1.))
            for k in ('strike','use','rawuse','cost','cap','growth','k','basal'):
                np.testing.assert_allclose(getattr(a,k),getattr(b,k),rtol=2.e-13)
            p,q=a.initial(),b.initial()
            for u in np.r_[np.linspace(-2,2,10),np.zeros(12)]:
                p,q=a.advance(p,u),b.advance(q,u)
            np.testing.assert_allclose(p.P,q.P,atol=1.e-14)
            np.testing.assert_allclose(p.R,q.R,atol=1.e-14)
    def test_duplication(self):
        grid=Box(9,6,7,5,-1.5,1.2,.3,.2)
        a=Sizes(BASELINE,fossil(rep='ends'),grid)
        b=Sizes(BASELINE,fossil(rep='split'),grid)
        p,q=a.initial(),b.initial()
        for v in np.repeat([.1,-1.,1.1,.1],30):
            p,q=a.advance(p,v),b.advance(q,v)
            np.testing.assert_allclose(p.P,q.P,atol=1.e-13)
            np.testing.assert_allclose(p.R,np.stack([q.R[:5].sum(axis=0),q.R[5:].sum(axis=0)]),atol=1.e-12)
    def test_prior(self):
        s=fossil()
        for exp in (-2.,.3,1.5):
            t=replace(s,prior=tuple(np.power(s.kg,exp)))
            np.testing.assert_allclose(t.preset(.78),s.preset(.78),atol=1.e-12)
    def test_middle(self):
        for x in np.arange(.05,1.,.10):
            s=single(x)
            for v in (-1.,0.,1.):
                f=expit(logit(.735)+v)
                for m in (1.e-5,.01,.05,.1):
                    p=s.preset(f,m)
                    self.assertAlmostEqual(p.sum(),1.)
                    self.assertAlmostEqual(p@s.loc,f)
                    self.assertAlmostEqual(p[1],m)
    def test_individual(self):
        for s in (fossil(),single()):
            m=SizeIndividuals(BASELINE,s,shape=(17,9,9))
            q=Quantitative(m);r=Scheme()
            p=q.initial(100,802,r)
            a=q.travel(p,[.3],[1],100,7398,r)
            tab=m.evaluate(p.bodies,'scipy')
            w,z=expected(m.w,Flock(p.bodies,p.R),tab,(100,m.m),m.m.K(.3))
            np.testing.assert_allclose(w,a.weights,rtol=1.e-13)
            np.testing.assert_allclose(z,a.end.R,rtol=1.e-13)
if __name__=='__main__':unittest.main()