import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pedigree import *
from permutations import matches,signature,ORDERS
class Pedigree(unittest.TestCase):
    def test_design(self):
        self.assertEqual(len(set(ORDERS)),70)
        self.assertEqual([len(matches(x)) for x in [1,2,3,'runs']],[228,28,0,132])
        for o in ORDERS:
            self.assertEqual(o.count('L'),4);self.assertIn(o[::-1],ORDERS)
    def test_labels(self):
        for n in range(1,244):
            x=(np.arange(n)%17)[:,None]
            q=ancestry_vector(x)
            self.assertLess(abs(q.mean()-.1),1.e-13)
            self.assertTrue((q>=-1.e-12).all() and (q<=1.+1.e-12).all())
    def test_backwards(self):
        sim=Individuals(shape=(13,9,9))
        u=equal_model(sim)
        for key in INHERIT:
            m=MODELS[key]
            z=sim.initial(75,3102)
            for engine in (sim,u):
                t=engine.travel(z,np.zeros(11),np.arange(12),75,60988,m,True)
                validate_ancestry(sim,t,m)
                idx=t.trace['frame_offset'];x=t.trace['traits'][:,0]
                A=np.eye(idx[1])
                accum=0.
                for j in range(1,len(idx)-1):
                    sl=slice(idx[j],idx[j+1])
                    if sl.start==sl.stop:break
                    a,b,c=t.trace['parents'][sl].T
                    if key=='clone':A=A[a]
                    elif key=='mosaic':A=A[np.where(c%2,b,a)]
                    else:A=.5*(A[a]+A[b])
                    y=labels_at(j,t.trace,m)
                    np.testing.assert_allclose(y,A.mean(axis=0),rtol=1.e-13,atol=1.e-13)
                    self.assertAlmostEqual((y@x[:idx[1]]),np.mean(A@x[:idx[1]]),places=11)
    def test_unselected_first(self):
        sim=Individuals(shape=(13,9,9));u=equal_model(sim)
        z=sim.initial(100,619)
        for r in INHERIT:
            m=MODELS[r]
            for s in range(19):
                a,b=[p.travel(z,[.2],[1],100,891111+s,m) for p in (sim,u)]
                np.testing.assert_array_equal(a.end.R,b.end.R)
                np.testing.assert_array_equal(a.first_weights,b.first_weights)
                self.assertEqual(len(a.end.bodies),len(b.end.bodies))
    def test_uniform_frequency(self):
        sim=Individuals(shape=(13,9,9));u=equal_model(sim)
        z=sim.initial(100,15,n=8);z.bodies[:,0]=np.linspace(-2.,1.,8)
        for r in INHERIT:
            a=np.zeros(len(z.bodies))
            for j in range(380):
                t=u.travel(z,[1.],[0,1],100,j+180876,MODELS[r],True)
                x=t.trace['parents'][len(a):]
                for k in range(1 if r=='clone' else 2):
                    a+=np.bincount(x[:,k],minlength=len(a))
            self.assertLess(np.max(abs(a-a.mean())/np.sqrt(a.mean())),5.)
if __name__=='__main__':unittest.main()