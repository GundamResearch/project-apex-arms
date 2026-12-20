import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from area import *
class TestPatchArea(unittest.TestCase):
    def test_scale(self):
        for c in (Trial(duration=2240),Trial(duration=4480,style='log')):
            q,alt,pre,low,high,shape=models(c)
            p=q.initial(c.scale,35,c.rule,n=123)
            A=q.travel(p,high[:1],[0,1],100,191,c.rule)
            for r in (2,4,8):
                B=q.travel(multiply(p,r),high[:1],[0,1],100*r,19,c.rule)
                np.testing.assert_allclose(B.weights,np.tile(A.weights,r),rtol=1e-13)
                np.testing.assert_allclose(B.end.R,A.end.R,rtol=1e-13)
                for i in ('x','relative_kg','sd','sa_x','a_z','h','z'):
                    np.testing.assert_allclose(A.obs[0,REPORT.index(i)],B.obs[0,REPORT.index(i)],atol=1.e-12)
    def test_rounding(self):
        c=Trial(duration=4480);q,alt,pre,low,high,shape=models(c)
        z=q.initial(100,854,c.rule)
        det=q.travel(z,low[:1],[1],100,245,c.rule)
        mu=det.weights.sum();counts=[]
        for j in range(512):
            t=alt.travel(z,low[:1],[1],100,make_seed(169365113,j),c.rule)
            np.testing.assert_allclose(t.weights,det.weights,rtol=1.e-13)
            np.testing.assert_allclose(t.end.R,det.end.R,rtol=1.e-13)
            counts.append(t.end.n)
        assert np.max(abs(np.array(counts)-mu))<1.
        self.assertLess(abs(np.mean(counts)-mu),.10)
    def test_sex_probability(self):
        from scipy.stats import poisson
        n=np.arange(101)
        for mu in [0.,.1,.5,2.,5.,10.,28.]:
            q=poisson.pmf(n,mu)@np.minimum(1.,2.**(1-n))
            self.assertAlmostEqual(q,2*np.exp(-mu/2)-np.exp(-mu),places=12)
if __name__=='__main__':unittest.main()
