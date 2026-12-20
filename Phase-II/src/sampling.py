"""AL. Adaptive-design lower bounds and implementable finite-sample estimates.
Counts refer to controlled binary trials, never observed fossil data.
"""
import numpy as np,pandas as pd
from scipy.special import expit,logit,ellipk,ellipj,ellipkm1
from scipy.optimize import brentq
from io_apex import *
from probes import nodes,kernel,explicit,atoms
from dataclasses import dataclass
from functools import lru_cache
from numpy.polynomial.chebyshev import chebval
from itertools import product
DEST=OUT/'sampling'
NALL=[64,256,1024,4096,16384,65536,262144,1048576]
DS=[.125,.25,.5,1.,2.,4.,8.]
PS=[.1,.25,.5,.8,.975]
def coefficients(d,P):
    r=nodes(d);c=.5*np.prod(-r);m=2*P-1.
    a=r[:,None];R=(a-r)/(1.-a*r)
    np.fill_diagonal(R,1.)
    W=2*c*(1./r-m)**2/(1.-m*m)/np.prod(R,1)
    return c*(P*(-1)**len(d)+1.-P),W,abs(c)
def residual(p,P,d):
    m=2*P-1.
    r=nodes(d)
    u=np.exp(1j*np.arccos(2.*p-1.))
    e=.5*np.prod(-r)*np.real((u-m)**2*kernel(u,r))
    return e/(1.-m*m)
def affine_check(d,P,check_atoms=False):
    intercept,w,bias=coefficients(d,P)
    p=np.r_[0.,np.linspace(.0001,.9999,203),1.]
    values=p/(p+(1.-p)*np.exp(-d[:,None]))
    pred=intercept+w@(values-P)
    expected=p*(1-p)/(P*(1-P))
    error=pred-expected-residual(p,P,d)
    affine=np.max(abs(error-(p-P)*(error[-1]-error[0])))
    assert affine<2.e-9
    # The bridge rates are common to the two sharp laws.
    center=intercept+w@(expit(logit(P)+.5*d)-P)
    assert abs(center-.5)<1.e-9
    atom=np.nan
    if check_atoms:
        e=[]
        for sign in [-1.,1.]:
            y,t=atoms(P,nodes(d),sign)
            theta=(y*(1.-y))@t/(P*(1-P))
            e.extend([abs(abs(theta-center)-bias),abs(explicit(y,t,d)-expit(logit(P)+.5*d)).max()])
        atom=max(e)
        assert atom<1.e-8
    return dict(n=len(d),P=P,bias=bias,l1=sum(abs(w)),residual=affine,midpoint=abs(center-.5),atoms=atom)
@dataclass(frozen=True)
class Elliptic:
    D:float
    def __post_init__(self):
        r=np.tanh(.25*self.D)
        for k,v in dict(r=r,K=ellipk(r**4),B=.5*ellipkm1(r**4)).items():object.__setattr__(self,k,v)
    @property
    def omega(self):return np.pi/(2.*self.K)
    @property
    def width(self):return 4.*self.r*self.B
    def sn(self,u):return self.r*ellipj(u,self.r**4)[0]
    def shifts(self,n):
        assert n%2==1
        y=np.linspace(1.,-1.,n+1)
        return 4.*np.arctanh(self.sn(self.K*y))
    def spectral(self,n):
        x=np.cos(np.pi*np.arange(n+1)/n)
        w=(-1.)**(np.arange(n+1)+(n-1)//2)/(n*x*x)
        w[[0,-1]]*=.5
        np.testing.assert_allclose([sum(abs(w)),w@x],[n,1.],atol=1.e-10)
        return w*self.omega/(4.*self.r)
    def lower(self,N):
        # van Trees prior of half-width a (u=a² below).
        u=brentq(lambda z:2.*N*z*z-np.pi**2*(1.-z)**3,0.,1.,xtol=1.e-15)
        two=1./(N+1.)
        # n odd. Stop after exponent exceeds 50. This is a lower bound
        # regardless of whether an omitted mode could have improved it.
        n=np.arange(1,3+50./(self.omega*self.B),2.)
        v=1./np.cosh(n*self.omega*self.B)**2
        slope=n*self.omega/(2.*self.r)
        a2=np.minimum(u,v)
        vt=slope**2/(N/(1.-a2)**2+np.pi**2/a2)
        a3=np.minimum(two,v)
        lb=slope**2*a3*np.exp(N*np.log1p(-a3))
        j,k=np.argmax(vt),np.argmax(lb)
        return dict(van_trees=np.sqrt(vt[j]),odd_vt=int(n[j]),a_vt=np.sqrt(a2[j]),
                bayes_pair=np.sqrt(lb[k]),odd_pair=int(n[k]),a_pair=np.sqrt(a3[k]),
                lower=np.sqrt(max(vt[j],lb[k])))
def envelope_sd(d,P):
    y=expit(logit(P)+d)
    best=np.clip(.5,np.minimum(P,y),np.maximum(P,y))
    return np.sqrt(best*(1.-best))
def allocate(mass,N):
    # integer allocation to within one proportional seat, at least one each.
    z=mass/mass.sum()*(N-len(mass))
    rows=np.floor(z).astype(int)+1
    left=N-rows.sum()
    if left>0:rows[np.argsort(-(z-np.floor(z)),kind='stable')[:left]]+=1
    assert np.min(rows)>0 and rows.sum()==N
    return rows
def design_score(d,P,N):
    a,b,c=coefficients(d,P)
    mass=abs(b)*envelope_sd(d,P);n=allocate(mass,N)
    var=np.sum(mass**2/n)
    lam=min(1.,.5*(.5-c)/(var+(.5-c)**2))
    error=np.hypot(lam*np.sqrt(var),.5-lam*(.5-c))
    return dict(cap=error,without_shrink=np.sqrt(c*c+var),shrink=lam,bias=c,noise=np.sqrt(var),probes=len(d),
                farthest=np.max(abs(d)),nearest=np.min(abs(d)),min_n=min(n),max_n=max(n),l1=sum(abs(b))),n
def design_grid(D):
    for u in np.geomspace(min(.006,.1*D),D,61):
        yield 'single',np.array([u])
        yield 'single',np.array([-u])
        yield 'pair',np.array([-u,u])
        z=Elliptic(u)
        for i in range(3,14,2):
            yield 'multiple',z.shifts(i)
def choose(D,P,counts):
    choices={N:{} for N in counts}
    for name,d in design_grid(D):
        # Same grid for every P. Group by family and solve budgets together.
        a,b,c=coefficients(d,P)
        mass=abs(b)*envelope_sd(d,P)
        for N in counts:
            prev=choices[N].get(name,(np.inf,None))
            var=mass.sum()**2/N
            lam=min(1.,.5*(.5-c)/(var+(.5-c)**2))
            bound=np.hypot(lam*np.sqrt(var),.5-lam*(.5-c))
            if bound>prev[0]:continue
            score,_=design_score(d,P,N)
            if score['cap']<prev[0]:choices[N][name]=(score['cap'],d)
    return choices
def trial_curve(law,P,d):
    if law=='easy':return np.full(len(d),P),0.
    if law=='ordinary':return expit(logit(P)+d),1.
    if law=='bridge':return expit(logit(P)+d/2.),.5
    if law.startswith('skew'):
        frac=.2 if law=='skew1' else .8
        x=P*(1.-frac);y=P+(1.-P)*(1.-frac)
        w=(P-x)/(y-x)
        return explicit(np.array([x,y]),np.array([1.-w,w]),d),1.-frac*(1.-frac)
    if law in ['adverse','favorable']:
        b=nodes(d)
        return expit(logit(P)+d/2.), .5*(1.+(1 if law=='adverse' else -1)*abs(np.prod(b)))
    raise ValueError
def trial(rng,law,P,d,N,reps):
    obs,theta=trial_curve(law,P,d)
    c,w,b=coefficients(d,P);meta,n=design_score(d,P,N)
    lam=meta['shrink']
    mu=.5+lam*(c+w@(obs-P)-.5)
    v=lam*lam*np.sum(w*w*obs*(1.-obs)/n)
    rmse=np.hypot(mu-theta,np.sqrt(v))
    x=rng.binomial(n,obs,size=(reps,len(d)))/n
    sim=.5+lam*(c+(x-P)@w-.5)
    loss=(sim-theta)**2
    mc=loss.mean();se=loss.std(ddof=1)/np.sqrt(reps)
    z=abs(mc-rmse**2)/(se+1.e-13)
    assert rmse<=meta['cap']+1.e-9 and z<7.
    return dict(law=law,theta=theta,expected=mu,bias_after=mu-theta,exact=rmse,mc=np.sqrt(mc),
                clipped=np.mean((sim.clip(0.,1.)-theta)**2)**.5,z=z,projects=reps)
def theory_check():
    import mpmath as mp
    mp.mp.dps=65
    rec=[]
    for D in DS:
        e=Elliptic(D)
        r=mp.tanh(mp.mpf(D)/4);K=mp.ellipk(r**4);B=mp.ellipk(1-r**4)/2
        sn=lambda v:r*mp.ellipfun('sn',v,r**4)
        for n in [1,3,9,21]:
            d=e.shifts(n)
            w=e.spectral(n)
            y=np.cos(np.arange(n+1)*np.pi/n)
            # Differentiate every mode up to interpolation order.
            err=max(abs((w@np.cos(k*np.arccos(y)))*4*e.r/e.omega-k*np.sin(k*np.pi/2)) for k in range(n+1))
            op=np.max(abs(4*np.arctanh(e.sn(np.linspace(1,-1,n+1)*e.K))-d))
            bdy=0.;refl=0.;node=0.
            for j in range(n+1):
                x=K*(1-mp.mpf(2*j)/n)
                node=max(node,abs(float(4*mp.atanh(sn(x)))-d[j]))
                bdy=max(bdy,float(abs(abs(sn(x+B*1j))-1)))
                refl=max(refl,float(abs(sn(x+B*.37j)-sn(2*K-x-B*.37j))))
            rec.append(dict(D=D,n=n,r=e.r,width=e.width,boundary=bdy,reflection=refl,nodes=node,modes=err,
                width_error=abs(e.width-float(4*r*B))))
    a=pd.DataFrame(rec)
    assert max(a[['boundary','reflection','nodes','modes','width_error']].max())<1.e-10
    a.to_csv(DEST/'elliptic.csv',index=False)
    print(a.groupby('D').max()[['width','boundary','reflection','nodes','modes']].to_string())
def audit():
    rng=np.random.default_rng(78324809)
    rows=[]
    for i in range(320):
        n=int(rng.integers(1,8))
        d=rng.choice(np.r_[-3.8:-.2:.4,.2:4.2:.4],n,False)
        P=rng.uniform(.025,.975)
        rows.append(affine_check(d,P,i<120))
    t=pd.DataFrame(rows);t.to_csv(DEST/'residual.csv',index=False)
    print(t.max().to_string())
    theory_check()
def experiments():
    rng=np.random.default_rng(12762903)
    rows=[];plans=[];mc=[]
    for D in DS:
        e=Elliptic(D)
        for P in PS:
            choices=choose(D,P,NALL)
            for N in NALL:
                info=dict(D=D,P=P,N=N,W=e.width,asymptote=np.log(N)/(2.*e.width*np.sqrt(N*P*(1.-P))),**e.lower(N))
                best,name=min((t[0],a) for a,t in choices[N].items())
                for group,(val,d) in choices[N].items():
                    meta,n=design_score(d,P,N)
                    if info['lower']>val+1.e-12:raise ValueError('inconsistent')
                    rows.append(dict(**info,group=group,selected=int(name==group),**meta))
                    if group!=name:continue
                    a,b,c=coefficients(d,P)
                    for k,(m,v,w) in enumerate(zip(n,d,b)):
                        plans.append(dict(D=D,P=P,N=N,group=group,index=k,count=m,d=v,weight=w,intercept=a,shrink=meta['shrink']))
                    if D in [.25,1.,4.,8.] and N in [256,4096,65536] and P in [.1,.5,.975]:
                        for law in ['easy','ordinary','bridge','skew1','skew2','adverse','favorable']:
                            mc.append(dict(D=D,P=P,N=N,group=group,limit=val,**trial(rng,law,P,d,N,8000)))
    t=pd.DataFrame(rows);m=pd.DataFrame(mc)
    t.to_csv(DEST/'risk.csv',index=False);m.to_csv(DEST/'simulation.csv',index=False)
    pd.DataFrame(plans).to_csv(DEST/'plans.csv',index=False)
    print(t[t.selected.eq(1)&t.P.eq(.5)&t.N.isin([256,4096,65536])][['D','N','group','probes','farthest','nearest','lower','cap','asymptote']].round(5).to_string(index=False))
    print('max z',m.z.max(),'projects',m.projects.sum(),'binary equivalents',(m.projects*m.N).sum())
    put(DEST/'details.json',dict(random_seeds=[78324809,12762903],decisions=len(t)//3,projects=int(m.projects.sum()),binary_equivalents=int((m.projects*m.N).sum())))
if __name__=='__main__':
    DEST.mkdir(exist_ok=True);audit();experiments()
