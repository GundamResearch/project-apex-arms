import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from closure import *
class Approximation(unittest.TestCase):
    def test_first_update(self):
        for style in ['log','ends']:identity(Trial(style=style))
    def test_degenerate(self):
        # With no variation a point trait follows the exact deterministic scalar map.
        c=Trial(duration=280,rule=Scheme(strength=0.))
        m,k,p,x=prepare(c);p[:,1]=0.
        y,s,d=moment_path(m,k[:51],p[:51],[0,51],x,initial_scale=100.)
        r=x[7:-3].reshape(m.m.G,m.m.n);n=x[0]
        a=m.evaluate(np.zeros((1,3)))
        for z in k[:51]:
            F,r=expected(m.w,(np.zeros((1,3)),r),a,(100./n,m.m),z)
            n*=F[0]
        self.assertAlmostEqual(y[0,-1,0],n,places=10)
        np.testing.assert_allclose(r,s[0],rtol=3.e-13)
        self.assertEqual(y[0,-1,1],0.)
    def test_runs(self):
        c=Trial();m,k,p,x=prepare(c)
        seeds=[3,5,17]
        y,s,d=moment_path(m,k,p,[0,len(k)],x,initial_scale=100.,noise='drift',seeds=seeds)
        for i,j in enumerate(seeds):
            z,t,u=moment_path(m,k,p,[0,len(k)],x,initial_scale=100.,noise='drift',seeds=[j])
            for a,b in ((y,z),(s,t),(d,u)):np.testing.assert_array_equal(a[i],b[0])
if __name__=='__main__':unittest.main()
