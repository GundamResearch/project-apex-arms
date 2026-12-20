import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from quantitative import *
class SyntheticVariance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.q=Quantitative(Individuals(shape=(13,9,9)))
    def test_external(self):
        import variation
        s=variation.groups()
        self.assertEqual([len(s[m]) for m in ['h2','CVA']],[1822,378])
        va,ve=reference()
        np.testing.assert_allclose(va**2/(ve**2+va**2),[.331,.378,.5225],rtol=1.e-5)
    def test_initial(self):
        r=Scheme(8)
        q=self.q;p=q.initial(100,54,r,n=8192)
        a,e,n=r.scales()
        y=p.additive.sum(axis=(-1,-2))
        np.testing.assert_allclose(y.std(axis=0),a,rtol=.04)
        np.testing.assert_allclose((p.bodies-y).std(axis=0),e,rtol=.04)
        self.assertLess(abs(p.sex.mean()-.5),.02)
    def test_meals(self):
        for f in (Food(),Food(11,.25)):
            q=Quantitative(Individuals(shape=(13,9,9),food=f))
            r=Scheme()
            p=q.initial(100,186,r)
            a=q.travel(p,[-1.],[0,1],100,6801,r)
            sim=q.m
            mat=sim.evaluate(p.bodies,interpolation='scipy')
            w,R=expected(sim.w,Flock(p.bodies,p.R),mat,(100,sim.m),sim.m.K(-1.))
            np.testing.assert_allclose(a.weights,w,rtol=1.e-13)
            np.testing.assert_allclose(a.end.R,R,rtol=1.e-13)
    def test_no_new_effects(self):
        q=self.q
        for k in [1,5,16,64]:
            r=Scheme(components=k,new_ratio=0,residual=0.)
            p=q.initial(100,171,r)
            z=q.travel(p,[.4],[0,1],100,706,r)
            for a in range(2):
                u=z.parents[:,a]
                self.assertTrue((p.sex[u]==a).all())
                b=p.additive[u]
                self.assertTrue(np.all(np.any(z.end.additive[:,:,:,a,None]==b,axis=-1)))
            np.testing.assert_allclose(z.end.bodies,z.end.additive.sum(axis=(-1,-2)),atol=2.e-14)
            np.testing.assert_allclose(z.obs[1,14:17],z.end.bodies.mean(axis=0),atol=1.e-14)
            np.testing.assert_allclose(z.obs[1,17:20],z.end.bodies.std(axis=0),atol=1.e-14)
            self.assertTrue(z.obs[1,20]==(z.end.sex==0).sum())
    def test_breeding_loss(self):
        for mode in MATING:
            q=self.q;r=Scheme(mode=mode)
            z=q.initial(100,70,r)
            z.sex[:]=0
            p=q.travel(z,np.zeros(2),[0,1,2],100,164,r)
            if mode=='pooled':
                self.assertGreater(p.end.n,0)
            else:
                self.assertEqual((p.end.n,p.extinct,p.reproductive_loss),(0,1,0))
                self.assertTrue(np.isnan(p.obs[2,1]))
                t=q.travel(p.end,[.8],[1],100,693,r)
                self.assertEqual((t.end.n,t.extinct,t.reproductive_loss),(0,0,0))
    def test_one_step_distribution(self):
        q=self.q
        for method in MATING:
            r=Scheme(components=4,mode=method)
            p=q.initial(100,130,r)
            a,e,u=r.scales()
            z=q.travel(p,[.4],[1],100,473,r)
            x,y=[z.weights[p.sex==k].sum() for k in range(2)]
            mu=dict(pooled=x+y,separate=x+y,female=2*x,harmonic=4*x*y/(x+y))[method]
            cnt=[];delta=[];noise=[];mom=[]
            for j in range(300):
                v=q.travel(p,[.4],[1],100,803007+j,r)
                cnt.append(v.end.n)
                target=v.end.additive
                b=target.sum(axis=(-1,-2))
                noise.append(v.end.bodies-b)
                agg=0.
                for side in (0,1):
                    y0=p.additive[v.parents[:,side]]
                    access=np.where(abs(target[:,:,:,side,None]-y0)<1.e-15,1.,0.)
                    agg+=access.sum(axis=(2,3))
                self.assertTrue(np.all(agg==7))
                mom.append(np.mean(v.end.sex))
                delta.append(b-.5*(p.additive[v.parents[:,0]].sum(axis=(-1,-2))+p.additive[v.parents[:,1]].sum(axis=(-1,-2))))
            self.assertLess(abs(np.mean(cnt)-mu)/np.sqrt(mu/len(cnt)),4.5)
            np.testing.assert_allclose(np.concatenate(noise).std(axis=0),e,rtol=.03)
            self.assertLess(abs(np.mean(mom)-.5),.017)
            self.assertTrue((abs(np.concatenate(delta).mean(axis=0))<.03*a).all())
    def test_scalar(self):
        if not has_simd():self.skipTest('AVX-512 unavailable')
        scalar=Quantitative(Individuals(shape=(13,9,9),vector=False))
        q=self.q;r=Scheme();p=q.initial(100,891,r)
        a,b=[m.travel(p,np.zeros(24),[1,6,24],100,917,r) for m in [q,scalar]]
        np.testing.assert_allclose(a.obs,b.obs,rtol=1.e-11,atol=1.e-12)
        np.testing.assert_array_equal(a.end.additive,b.end.additive)
if __name__=='__main__':unittest.main()