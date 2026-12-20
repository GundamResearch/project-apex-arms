from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cohorts import *
class Ages(unittest.TestCase):
    def test_neutral_lifetime(self):
        for variant in ORDER:
            for rate in (.55,.75,.9):
                a=Life(growth=variant,retention=rate)
                np.testing.assert_allclose(a.projection()@a.l,a.l,rtol=1.e-13)
                self.assertAlmostEqual(max(abs(np.linalg.eigvals(a.projection()))),1.,places=11)
                self.assertAlmostEqual(a.fractions[0],a.entry)
                self.assertTrue(a.fractions[-1]>.95)
                self.assertTrue(np.all(np.diff(a.fractions)>=0))
    def test_synthetic_ledger(self):
        u=Scheme()
        for cfg in [Life(),Life(growth='NoXM',juvenile_relief=0.,growth_cost=.8,allometry_h=.05,allometry_z=-.03)]:
            for food in (Food(),Food(11,1.)):
                q=Overlap(Individuals(shape=(13,9,9),food=food),cfg)
                p=q.initial(100,782,u)
                for i in range(25):
                    a=q.travel(p,[.45],[0,1],100,81911+i,u)
                    w,r=audit_first(q,p,100,q.m.m.K(.45))
                    np.testing.assert_allclose(a.end.p.R,r,rtol=1.e-12)
                    np.testing.assert_allclose(a.audit,w,rtol=1.e-12,atol=2.e-14)
                    kids=a.end.age==0
                    for j in (0,1):
                        z=a.parents[kids,j]
                        self.assertTrue((p.p.sex[z]==j).all())
                        self.assertTrue((cfg.fractions[p.age[z]]>=cfg.maturity).all())
                    ix=a.parents[~kids,0]
                    np.testing.assert_array_equal(a.end.p.bodies[~kids],p.p.bodies[ix])
                    np.testing.assert_array_equal(a.end.age[~kids],p.age[ix]+1)
                    np.testing.assert_array_equal(a.end.p.additive[~kids],p.p.additive[ix])
                    self.assertEqual(a.retained,len(ix))
                    self.assertEqual(a.born,kids.sum())
                    p=a.end
    def test_terminal(self):
        u=Scheme()
        q=Overlap(Individuals(shape=(13,9,9)))
        p=q.initial(100,56111,u)
        p.p.sex[:]=1
        a=q.travel(p,np.zeros(15),[0,2,15],100,171,u)
        self.assertEqual(a.reproductive_loss,0)
        self.assertLessEqual(a.lost,len(q.life.nodes))
        self.assertEqual(a.born,0)
        self.assertEqual(a.end.n,0)
        self.assertTrue(np.isnan(a.obs[-1,1]))
    def test_new_input_variance(self):
        u=Scheme(initial=0.)
        q=Quantitative(Individuals(shape=(13,9,9)))
        z=q.initial(128,2207031,u)
        vals=[q.travel(z,[-.9],[1],128,j+73100,u).end.additive.sum(axis=(-1,-2)) for j in range(100)]
        dev=np.concatenate(vals)
        expected=u.scales()[2]
        np.testing.assert_allclose(dev.std(axis=0),expected,rtol=.03)
        self.assertTrue(np.all(abs(dev.mean(axis=0))<expected*.04))
if __name__=='__main__':unittest.main()