import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from population import *
from native import Native,has_simd
from mechanics import shell,REF,M0,I0,F0,metrics
class Model(unittest.TestCase):
 def setUp(self):self.small=Box(13,9,7,7,-2.,.8,.37,.20)
 def test_identity(self):
    r=shell(0.,0.,0.,details=True)
    np.testing.assert_allclose(r['mass'],M0)
    np.testing.assert_allclose(r['inertia'][0],REF['whole_I'],atol=3e-10)
    self.assertAlmostEqual(F0,24271.767164179106,places=7)
 def test_mass_similarity(self):
    x=np.linspace(-3,1.5,18)
    r=metrics(x,0.,0.,distal=0.)
    np.testing.assert_allclose(r['kg'],M0*np.exp(x))
    np.testing.assert_allclose(r['turn_rel'],np.exp(-2*x/3))
    np.testing.assert_allclose(r['yaw_kgm2'],I0*np.exp(5*x/3))
    np.testing.assert_allclose(r['bite_N'],F0*np.exp(2*x/3))
    np.testing.assert_allclose(r['swing_rel'],1.)
 def test_physics(self):
    rng=np.random.default_rng(72210)
    x,h,z,t=rng.uniform([-2.9,-.56,-.36,-.2],[1.27,.56,.36,.2],(830,4)).T
    for bal in (0.,.5,1.):
        r=shell(x,h,z,balance=bal,tail=t,details=True)
        np.testing.assert_allclose(r['mass'],M0*np.exp(x))
        means=np.array([p['mass'] for p in REF['parts']])
        np.testing.assert_allclose(np.linalg.det(r['A'])*means,r['wt'])
        self.assertTrue(np.min(np.linalg.eigvalsh(r['V']))>0)
        self.assertTrue(np.min(np.linalg.eigvalsh(r['inertia']))>0)
 def test_food(self):
    for c in [.03,.10,.70,1.]:
        for key in ['log','linear']:
            d=Food(13,c,key)
            for u in [-2.,0.,1.45]:
                K=supply(BASELINE,d,u)
                Z=supply(BASELINE,Food(),u)
                mass=np.geomspace(BASELINE.agile_mass,BASELINE.large_mass,13)
                a=mass if key=='linear' else np.log(mass)
                self.assertAlmostEqual(K.sum(),Z.sum(),places=10)
                self.assertAlmostEqual(K@a,Z@a[[0,-1]],places=10)
 def test_accounting(self):
    for g in [Food(),Food(9,.5),Food(4,1.,'linear','both')]:
        m=Population(box=self.small,food=g)
        s=m.initial()
        for i in range(85):
            s,r=m.advance(s,u=np.sin(i*.13),audit=True)
            self.assertAlmostEqual(r['debited'],r['removed'],places=11)
            self.assertLessEqual(r['credited'],r['removed']+1e-12)
            self.assertLess(abs(r['diffusion_error']),1e-11)
            self.assertGreaterEqual(min(s.P.min(),s.R.min()),0.)
 def test_order_null(self):
    a,b=paths(.67,83,50,81)
    m=Population(box=self.small)
    p=m.run(a,mode='product');q=m.run(b,mode='product')
    self.assertLess(np.linalg.norm(p.P-q.P,ord=1),1e-12)
    self.assertGreater(np.linalg.norm(m.run(a).P-m.run(b).P,ord=1),.005)
    for t in m.T:
        np.testing.assert_allclose(t.sum(0),1.)
        np.testing.assert_allclose(t,t.T,atol=1.e-14)
 def test_transplant(self):
    m=Population(box=self.small)
    a=m.run(np.ones(15));b=m.run(-np.ones(25))
    hybrids=[cross(a,b,i) for i in range(16)]
    out=np.array([[*m.stats(m.run([0.]*8,v)).values()] for v in hybrids])
    np.testing.assert_allclose(apportion(out).sum(0),out[15]-out[0],rtol=1e-10,atol=1e-10)
    self.assertAlmostEqual(price(by_size(m,a),by_size(m,b)).sum(),m.stats(b)['x']-m.stats(a)['x'])
 def test_independent_engines(self):
    for box,f,sel in [(self.small,Food(5,.35),1.2),(Box(12,8,8,6),Food(),1.),(Box(9,9,16,9),Food(3,1.),.88)]:
        w=replace(BASELINE,selection=sel,sz=.027)
        p=Population(w,box,f)
        for mode in MODES:
            seq=np.cos(np.arange(30)*.45)
            q=p.run(seq,mode=mode)
            for vec in ([False,True] if has_simd() else [False]):
                e=Native(p,vec)
                r,out=e.trace(seq,times=[0,11,30],mode=mode)
                np.testing.assert_allclose(r.P,out[30].P,atol=0.,rtol=0.)
                np.testing.assert_allclose(q.P,r.P,atol=2.e-14,rtol=1.e-10)
                np.testing.assert_allclose(q.R,r.R,atol=2.e-14,rtol=1.e-10)
                np.testing.assert_allclose(p.run(seq[:11],mode=mode).P,out[11].P,atol=2.e-14)
 def test_long(self):
    m=Population()
    series=paths()[0]
    a=m.run(series)
    b=Native(m,has_simd()).run(series)
    self.assertLess(np.linalg.norm(a.P-b.P,1),1.e-10)
    self.assertLess(abs(a.R-b.R).max(),1.e-10)
if __name__=='__main__':unittest.main(verbosity=2)