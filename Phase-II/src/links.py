"""Z. Same reference-stage probabilities, alternative link functions.
All links are scaled so dF/dk=1/4 at F=.5. No kinetic re-fitting.
"""
from lineages import *
from scipy.special import ndtr,ndtri,log_ndtr
import itertools
LNS=('logistic','normal','cloglog','loglog')
FAMILIES=tuple(itertools.product(LNS,repeat=2))
C1=np.sqrt(2*np.pi)/4.
C2=.5/np.log(2.)
def prob(neglog,delta,name):
    s=np.asarray(neglog)
    if name=='logistic':return shifted(s,delta)
    if name=='normal':return ndtr(-ndtri(-np.expm1(-s))+C1*delta)
    if name=='loglog':return np.exp(-s*np.exp(-C2*delta))
    if name=='cloglog':
        with np.errstate(divide='ignore'):
            return -np.expm1(np.log(-np.expm1(-s))*np.exp(C2*delta))
    raise KeyError
def elastic(t,name):
    t=np.asarray(t)
    if name=='logistic':return -np.expm1(-t)
    if name=='normal':
        y=-ndtri(-np.expm1(-t))
        return .25*np.exp(t-y*y*.5)
    if name=='cloglog':
        with np.errstate(divide='ignore',invalid='ignore'):
            return np.where(t>0.,-C2*np.expm1(t)*np.log(-np.expm1(-t)),0.)
    if name=='loglog':return C2*t
    raise KeyError
def factors(a,t,uv):
    u,v=mass_tangent(a)[:2]
    return elastic(t,uv[0])*u+elastic(a.s-t,uv[1])*v
def changes(a,t,uv):
    x=np.array([-.00001,0.,.00001])
    U,V,S=a.mv(x[:,None]*np.eye(3)[0])
    t0=prob(t,U[:,None],uv[0]);t1=prob(a.s-t,V[:,None],uv[1])
    e0=abs(t0[1]*t1[1]-np.exp(-a.s)).max()
    g=np.log(t0*t1)
    e1=abs((g[2]-g[0])/2.e-5-factors(a,t,uv)).max()
    if e0>1.e-12 or e1>2.e-8:raise ArithmeticError((uv,e0,e1))
    return e0,e1
def custom(w,food,t,uv,shape):
    m=Individuals(w,food,shape)
    assert all(np.min(abs(c))<1.e-14 for c in m.mesh)
    s=Factorization(m.m)
    g=m.m;n=s.n
    a,b,c=response(w,g.x,g.h,g.z,g.v)
    pu=prob(t,(a-s.a0)[:,None],uv[0]);pv=prob(s.s-t,(b-s.b0)[:,None],uv[1])
    K=c[:,None]*pu*pv
    m.table[:,:n]=K;m.table[:,n:2*n]=K*np.repeat(g.use,g.n,axis=1)
    err=np.max(abs(m.evaluate(np.zeros((1,3)))[0,:2*n+2]-s.reference[:2*n+2]))
    if err>1.e-12:raise ArithmeticError(err)
    return Quantitative(m)
def evaluate(a,tag):
    fn,W,*_=group_grad(a,collect_shapes(a.m)[1],collect_shapes(a.m)[3])
    box=a.bounds(tag)
    assert W.min()>=-1.e-12
    coef=fn(a.t)-W@factors(a,a.t,FAMILIES[0])
    for uv in FAMILIES:
        t=(box.upper,.9*box.upper+.1*a.t,a.t,.9*box.lower+.1*a.t,box.lower)
        d=np.stack([coef+W@factors(a,z,uv) for z in t])
        assert np.min(np.diff(d,axis=0))>=-1.e-11
        yield uv,d
def check():
    t=-np.log(np.linspace(.0001,1.,257))
    for name in LNS:
        np.testing.assert_allclose(prob(t,0.,name),np.exp(-t),atol=5.e-14)
        assert np.max(np.diff(elastic(t,name)))<0.
        np.testing.assert_allclose(elastic(np.log(2.),name),.5,atol=1.e-14)
    a=Factorization(basis(BASELINE,designs()['log']))
    b=a.bounds('local')
    for uv,d in evaluate(a,'local'):
        for t in (a.t,b.lower,b.upper):changes(a,t,uv)
        q=custom(a.w,a.m.food,a.t,uv,(17,5,5))
        z=forcing(q.m,.735,1)
        assert z.shape==(1,11)
if __name__=='__main__':check();print('four-by-four links verified')