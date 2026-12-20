"""Sharp local identification bounds for two components of a capture curve.
All allowed latent decompositions agree on every prey and defence cell for
a point reference predator, at every supply, crowding and density. The
reference is the same within each world. See protocol/24_decomposition.md.
"""
from io_apex import *
from population import *
from mechanics import metrics
from derivative import mass_tangent
from individual import Individuals,reference_values,arr
from margin import fixed,monomorphic,basis
from design import designs
from scipy.special import logit,expit
from scipy.optimize import linprog
import numpy as np,pandas as pd,warnings
from typing import NamedTuple
R=OUT/'split'
class Bounds(NamedTuple):
    lower:np.ndarray
    upper:np.ndarray
    D:np.ndarray
    direct:np.ndarray
def network(s,base,mode='ordered',tol=.10,extra=()):
    """Solve constraints on t=-ln p, with s-t=-ln q.
    D[i,j] is an upper bound on t[j]-t[i]. Last node fixed to zero.
    """
    assert s.ndim==2 and s.shape==base.shape
    m,d=s.shape;n=s.size;ground=n
    graph=np.full((n+1,n+1),np.inf)
    np.fill_diagonal(graph,0.)
    lo=np.zeros(n);hi=s.ravel().copy()
    b=base.ravel();a=hi.copy()
    if mode in ('label','local'):
        # Disclose which of p and q is smaller on every cell.
        hi[b<a*.5]=a[b<a*.5]*.5;lo[b>a*.5]=a[b>a*.5]*.5
    if mode=='local':
        lo=np.maximum(lo,b-tol);hi=np.minimum(hi,b+tol)
    assert mode in ('free','ordered','label','local')
    for j,L,H in extra:
        lo[j]=max(lo[j],L);hi[j]=min(hi[j],H)
    graph[ground,:n]=hi;graph[:n,ground]=-lo
    if mode!='free':
        for i in range(n):
            if i+d<n:
                j=i+d
                # Larger opportunities are no harder to reach and no easier to control.
                graph[i,j]=min(0.,a[j]-a[i])
            if i%d<d-1:
                j=i+1
                # Higher defence can only increase the difficulty of either task.
                graph[j,i]=0.;graph[i,j]=a[j]-a[i]
    D=graph.copy()
    for i in range(n+1):
        D=np.minimum(D,D[:,i,None]+D[None,i,:])
    if np.diag(D).min()<-1.e-10:raise ValueError('inconsistent constraints')
    for x in [D[ground,:n],-D[:n,ground]]:
        t=np.r_[x,0.]
        if np.max(t[None,:]-t[:,None]-graph)>1.e-9:raise ArithmeticError('infeasible bound')
    return Bounds(-D[:n,ground],D[ground,:n],D,graph)
def verify_lp(bounds,all_sites=False):
    """Independently reconstruct the extrema as linear programmes."""
    b=bounds.direct;n=len(b)-1
    i,j=np.where(np.isfinite(b)&~np.eye(n+1,dtype=bool))
    coeff=(np.eye(n+1)[j]-np.eye(n+1)[i])[:,:n]
    rhs=b[i,j];tests=[np.ones(n),np.arange(1,n+1.)/n]
    if all_sites:tests+=list(np.eye(n))
    error=[]
    for value in tests:
        for sign,vec in [(1.,bounds.lower),(-1.,bounds.upper)]:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',message='Unrecognized options')
                sol=linprog(sign*value,A_ub=coeff,b_ub=rhs,bounds=(None,None),method='highs',options={'threads':1,'primal_feasibility_tolerance':1.e-9})
            if not sol.success:raise ArithmeticError(sol.message)
            error.append(abs(sol.fun-sign*vec@value))
    return max(error),len(error)
def response(w,x,h,z,v):
    """Trait effects. Center separately on the actual reference of each world."""
    leg=v['hip_m']/(H0*np.exp(x/3))
    A=w.turnslope*(.7*w.turn_gain*np.log(v['turn_rel'])+.3*np.log(v['acc_rel']))
    B=w.biteslope*(w.inc*(np.log(v['bite_N']/F0)+(w.exp_bite-2/3)*x+2*h*(w.head_eff-1))+(1.-w.inc)*x)
    encounter=w.attack*np.exp(x*w.search)*leg**.35
    return A,B,encounter
def shifted(logq,change):
    # logistic(logit(exp(-logq))+change). Valid at either stage = 1.
    return 1./(1.+np.expm1(logq)*np.exp(-change))
@dataclass(frozen=True)
class Slope:
    constant:float
    weights:np.ndarray
    a:float
    b:float
    Z:float
    min_ratio:float
    def value(self,s,t):
        return self.constant+(((1.-np.exp(-t))*self.a+(1.-np.exp(t-s))*self.b)*self.weights).sum(axis=-1)
    def bounds(self,s,network):
        if self.weights.min()<-1.e-12 or not self.a<0<self.b:raise ArithmeticError('sign restriction')
        return self.value(s,network.upper),self.value(s,network.lower)
class Factorization:
    def __init__(self,m):
        self.m=m;self.w=w=m.w
        f=m.food
        if w.response!=3 or f.armour!='split':raise ValueError('requires product with split defences')
        self.n=m.n*m.G
        self.qgrid=np.linspace(0.,1.,m.G)
        self.v0=v0=metrics(0.,0.,0.,distal=w.distal,balance=w.balance,tail=w.tail)
        a,b,c=response(w,np.zeros(1),np.zeros(1),np.zeros(1),v0)
        self.a0=float(a[0]);self.b0=float(b[0]);self.enc0=float(c[0])
        self.masses=m.masses
        self.grid=m.d
        q=self.qgrid[:,None];deficit=w.defence*(m.d[None,:]-.30)
        u=self.a0+w.turnslope*(w.agile_offset+w.speed_scale*np.log(self.masses[:,None]/.105)-deficit*(1-q))
        v=self.b0+w.biteslope*(w.jaw_offset-(2/3)*np.log(self.masses[:,None]/.96)-deficit*q)
        self.u0=u.ravel();self.vv0=v.ravel()
        self.t=np.logaddexp(0.,-u).ravel()
        self.s=self.t+np.logaddexp(0.,-v).ravel()
        self.V=np.exp(-self.s)
        self.reference=reference_values(w,f,np.zeros((1,3)),self.grid)[0]
        self.edible=self.reference[self.n:2*self.n]
        self.cost0,self.cap0=self.reference[2*self.n:2*self.n+2]
        np.testing.assert_allclose(self.V*c[0],self.reference[:self.n],rtol=3.e-13)
    def bounds(self,mode='ordered',tol=.10,extra=()):
        f=(self.m.G,self.m.n)
        b=network(self.s.reshape(f),self.t.reshape(f),mode,tol,extra)
        if not extra:
            np.testing.assert_array_less(self.t,b.upper+1.e-10)
            np.testing.assert_array_less(b.lower-1.e-10,self.t)
        return b
    def mv(self,y):
        x,h,z=np.asarray(y).reshape(-1,3).T;w=self.w
        v=metrics(x,h,z,distal=w.distal,balance=w.balance,tail=w.tail)
        a,b,c=response(w,x,h,z,v)
        return a-self.a0,b-self.b0,c
    def strike(self,y,t):
        a,b,c=self.mv(y)
        return c[:,None]*shifted(t,a[:,None])*shifted(self.s-t,b[:,None])
    def evaluate(self,y,t):
        y=np.asarray(y).reshape(-1,3)
        q=reference_values(self.w,self.m.food,y,self.grid)
        k=self.n
        A=self.strike(y,t)
        q[:,k:2*k]*=A/q[:,:k]
        q[:,:k]=A
        return q
    def inputs(self,f,density=.6,initial='source',stocks=None):
        m=self.m;w=self.w
        if stocks is not None:return np.asarray(stocks).ravel(),density
        k=m.K(logit(f)-logit(w.heavy))
        if initial=='source':p=k[:,None]*m.src[None,:]*.78
        elif initial=='rare':
            p=k[:,None]*fixed(m)[0];density=0.
        elif initial=='resident':
            n,u=monomorphic(m,self.reference[None,:],fixed(m)[0],k,np.array([density]),steps=500)
            return u[0],n[0]
        else:raise ValueError(initial)
        return p.ravel(),density
    def _parts(self,stock,density):
        v=float(self.edible@stock)
        d=1.+self.w.interference*density+v/self.cap0
        hazard=self.reference[:self.n]*density/d
        pay=stock*safe_ratio(hazard)
        u=float(self.edible@pay)
        return v,d,pay,u
    def weight(self,y,t,stock,density):
        """Rare individual's replacement in the field created by resident point references."""
        v,d,pay,u=self._parts(stock,density)
        p=self.evaluate(y,t);n=self.n
        E=p[:,n:2*n];cost=p[:,2*n];cap=p[:,2*n+1]
        den=1.+self.w.interference*density+(E@stock)/cap
        return self.w.survival+(1.-self.w.survival)*((E@pay)/(cost*den))**self.w.selection
    def derivative(self,axis=0,step=1.e-5):
        y=np.eye(3)[axis]*np.array([[-step],[step]])
        a,b,c=self.mv(y)
        mat=reference_values(self.w,self.m.food,y,self.grid)
        # Natural-log derivatives of performance and maintenance. Use symmetric, small
        # differences for the two squared positive-part terms.
        def grad(x):return float(np.diff(x)[0]/(2.*step))
        A=grad(a);B=grad(b);C=grad(np.log(c))
        cost=grad(np.log(mat[:,2*self.n]));cap=grad(np.log(mat[:,2*self.n+1]))
        ratio=(self.masses/self.w.carry)**(3*self.w.shape)
        recovery=np.repeat(ratio/(1.+ratio),self.m.n) if axis==0 else np.zeros(self.n)
        return A,B,C,cost,cap,recovery
    def slope(self,stock,density,axis=0,derivative=None):
        a,b,c,cost,cap,recovery=(mass_tangent(self) if axis==0 else self.derivative(axis)) if derivative is None else derivative
        v,d,pay,u=self._parts(stock,density)
        z=u/(self.cost0*d)
        s=self.w.survival
        y=(1.-s)*z**self.w.selection
        rate=self.w.selection*y/(s+y)
        weights=rate*self.edible*(pay/u-stock/(self.cap0*d))
        constant=weights@(c+recovery)+rate*(v/(self.cap0*d)*cap-cost)
        ratio=np.min(np.divide(pay,stock,out=np.ones_like(stock),where=stock>0))-u/(self.cap0*d)
        return Slope(constant,weights,a,b,z,ratio)
    def verify(self,bounds,stock,n):
        scale=2.e-5
        z=self.slope(stock,n)
        err=[];values=[];e2=[]
        for t in (self.t,bounds.lower,bounds.upper,.5*(bounds.lower+bounds.upper)):
            y=np.array([[-scale,0.,0.],[0.,0.,0.],[scale,0.,0.]])
            u=self.weight(y,t,stock,n);values.append(u[1])
            err.append(abs((np.log(u[2])-np.log(u[0]))/(2.*scale)-z.value(self.s,t)))
            e2.append(np.max(abs(self.strike(y[1],t)[0]-self.reference[:self.n])))
        return max(err),np.ptp(values),max(e2)
def chart():
    for style in ['ends','log']:
        a=Factorization(basis(BASELINE,designs()[style]))
        print(style,a.a0,a.b0,a.derivative()[:5])
        for key in ['ordered','label','local']:
            b=a.bounds(key);print(key,verify_lp(b))
            for f in [.25,.50,.65,.735,.8,.875,.95]:
                stock,n=a.inputs(f);g=a.slope(stock,n)
                l,h=g.bounds(a.s,b)
                print(f,np.round([l,g.value(a.s,a.t),h,g.min_ratio,*a.verify(b,stock,n)[:1]],5))
if __name__=='__main__':chart()
