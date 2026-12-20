"""Regression checks for the extended arm geometry and allocation."""
import unittest
import numpy as np
from anatomy import G0,MIN,MAX,BASE,V0,P0,M0,REF,tensor
from reach import geom,pose,angles,WINDOW
class Anatomy(unittest.TestCase):
    def test_origin(self):
        a=tensor(G0,True)
        np.testing.assert_allclose(a['wt'][0],BASE)
        np.testing.assert_allclose(a['V'][0],V0,atol=1e-11)
        np.testing.assert_allclose(a['ctr'][0],P0,atol=1e-11)
        np.testing.assert_allclose(a['I'][0],REF['whole_I'],atol=1e-6)
    def test_closure(self):
        g=np.random.default_rng(19).uniform(MIN,MAX,(100,25))
        a=tensor(g,True)
        np.testing.assert_allclose(a['wt'].sum(1),M0*np.exp(g[:,0]),atol=1e-9)
        self.assertTrue((a['body_remain']>0).all() and (np.linalg.eigvalsh(a['I'])>0).all())
    def test_pose_reference(self):
        from witness import remap,certify_bank,W,tiered
        if not (W/'basis_arm.npz').exists():self.skipTest('BF5 files not generated')
        for name in ['basis','narrow','shift','inner']:
            a,k=certify_bank(name);theta,_=tiered(name)
            for l in [.51,1.,1.72,2.42]:
                table=remap(a,k,l);ids=table['idx'][::8191]
                info,bones=pose(theta[ids],l,name,True);O=geom(name)[0]
                self.assertTrue(bones['clear'].all())
                for index,key in zip(['elbow','wrist','finger'],['J','K','D']):
                    x=bones[key].copy()
                    x[:,0]-=O[0];x[:,1]*=-1;x[:,2]=O[2]-x[:,2]
                    np.testing.assert_allclose(table[index][::8191,:3],x,atol=2.e-7)
    def test_rejected_frame(self):
        from witness_audit import W,row,evaluate_bank
        if not row('trunk').exists():self.skipTest('BF5 files not generated')
        query=np.array([[2.2013907562289385,.8475876479409635,1.2133391387344246,.4894184177293433,1.1538013007804697]])
        a,i,b,k=evaluate_bank('trunk',query,False)
        self.assertEqual(float(b[0]),0.)
        self.assertEqual(int(k[0]),-1)
if __name__=='__main__':unittest.main()