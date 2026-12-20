"""Analytic tangent and adjoint of the simultaneous population map.
Compare to finite differences and true paired replays before using.
"""
from population import *
from native import Native,has_simd
from scipy.sparse.linalg import LinearOperator,eigs,gmres,ArpackNoConvergence
from scipy.special import logit
from scipy.optimize import linear_sum_assignment
from io_apex import *
from dataclasses import dataclass
def compress(s):
    if isinstance(s,State):return np.concatenate((s.P,s.R.ravel()))
    return s
def expand(m,t):return State(t[:m.N],t[m.N:].reshape(m.G,m.n))
def dchi(x):
    # derivative of (1-exp(-x))/x with analytic limit when x -> 0
    out=np.empty_like(x)
    a=x<1.e-3
    v=x[a]
    out[a]=-.5+v*(1/3+v*(-1/8+v*(1/30+v*(-1/144+v/840))))
    out[~a]=(np.exp(-x[~a])-safe_ratio(x[~a]))/x[~a]
    return out
def dk(m,u=0.):
    base=driver(m.w,u)
    f=base[1]/base.sum()
    p=m.K(u)/base.sum()
    frac=m.food.bridge
    b=np.zeros(m.G)
    b[[0,-1]]=[-1,1]
    out=(1-frac)*b
    if frac:
        raw=p.copy()
        raw[[0,-1]]-=(1-frac)*base/base.sum()
        raw/=frac
        coord=np.linspace(0.,1.,m.G)
        if m.food.moment=='linear':coord=(m.masses-m.masses[0])/(m.masses[-1]-m.masses[0])
        rel=coord-f
        v=raw@(rel**2)
        assert abs(raw@rel)<1e-9
        out+=frac*raw*rel/v
    return out*(base.sum()*f*(1-f))
class Tangent:
    """J=dNext/dState and dNext/dlogit(f). No symmetry of J is assumed."""
    def __init__(self,m,state,u=0.):
        self.m=m
        self.state=state
        self.u=u
        self.K=m.K(u)
        self.Kprime=dk(m,u)
        P,R=state
        self.P=P
        self.B=R.ravel()
        self.n=m.N+m.G*m.n
        w=m.w
        self.inv=1/(1+w.interference*P.sum()+(m.rawuse@self.B)/m.cap)
        hz=(P*self.inv)@m.strike
        self.chi=safe_ratio(hz)
        self.dchi=dchi(hz)*self.B
        self.s=np.exp(-hz)
        self.left=(self.B*self.s).reshape(m.G,m.n)
        self.meal=m.rawuse@(self.B*self.chi)
        self.hazard=hz
        ratio=self.meal*self.inv/m.cost
        self.fit=w.survival+(1-w.survival)*ratio**w.selection
        self.popprime=P*(1-w.survival)*w.selection*ratio**(w.selection-1)/m.cost
        self.crowd=m.k/self.K
        self.sum=self.left.sum(1)
        self.c=1/(1+self.crowd*self.sum)
        self.J=LinearOperator((self.n,self.n),matvec=lambda v:self.advance(v),rmatvec=lambda v:self.pull(v)[0],dtype=np.float64)
        self.b=self.advance(np.zeros(self.n),1.)
    def gradient(self,x=None):
        x=self.m.x if x is None else x
        return np.r_[(x-self.P@x/self.P.sum())/self.P.sum(),np.zeros(self.n-self.m.N)]
    def advance(self,v,delta=0.):
        m=self.m
        p=v.ravel()[:m.N];b=v.ravel()[m.N:]
        q=self.Kprime*delta
        inv=-(self.inv**2)*(m.w.interference*p.sum()+(m.rawuse@b)/m.cap)
        h=(p*self.inv+self.P*inv)@m.strike
        left=(self.s*(b-self.B*h)).reshape(m.G,m.n)
        meal=m.rawuse@(b*self.chi+self.dchi*h)
        y=m.diffuse(self.fit*p+self.popprime*(self.meal*inv+self.inv*meal))
        cprime=-self.c**2*self.crowd*(left.sum(1)-q*self.sum/self.K)
        r=m.growth*(left*self.c[:,None]+self.left*cprime[:,None])
        z=(1-m.w.immigration)*(r@m.T[3])+m.w.immigration*q[:,None]*m.src[None,:]
        return np.concatenate((y,z.ravel()))
    def pull(self,d):
        m=self.m
        a=d.ravel()[:m.N];r=d.ravel()[m.N:].reshape(m.G,m.n)
        z=m.diffuse(a) # every zero-flux axis kernel is symmetric
        pop=z*self.fit
        inv=z*self.popprime*self.meal
        access=(self.popprime*z*self.inv)@m.rawuse
        renew=(1-m.w.immigration)*(r@m.T[3].T)*m.growth
        cs=(renew*self.left).sum(1)*self.c**2*self.crowd
        k=m.w.immigration*(r@m.src)+cs*self.sum/self.K
        left=(renew*self.c[:,None]-cs[:,None]).ravel()
        stock=left*self.s+access*self.chi
        h=access*self.dchi-left*self.s*self.B
        coeff=m.strike@h
        pop+=self.inv*coeff
        inv+=self.P*coeff
        denom=-inv*self.inv**2
        pop+=m.w.interference*denom.sum()
        stock+=(denom/m.cap)@m.rawuse
        return np.concatenate((pop,stock)),k@self.Kprime
    def susceptibility(self,rtol=1e-10):
        mat=LinearOperator(self.J.shape,matvec=lambda v:v-self.advance(v),dtype=np.float64)
        y,status=gmres(mat,self.b,restart=100,rtol=rtol,atol=1.e-13,maxiter=30)
        err=np.linalg.norm(mat@y-self.b)
        if status!=0:raise ArithmeticError((status,err))
        return y,err
    def modal(self,nmode=8):
        # Sort and pair left and right eigenvectors. Linear products below are
        # bilinear (no conjugation) after matching the same complex eigenvalue.
        opts=dict(k=nmode,which='LM',tol=1.e-10,maxiter=7000,v0=np.random.default_rng(48813).standard_normal(self.n),ncv=max(2*nmode+5,36))
        lam,right=eigs(self.J,**opts)
        l2,left=eigs(self.J.T,**opts)
        ii,jj=linear_sum_assignment(abs(lam[:,None]-l2[None,:]))
        assert list(ii)==list(range(nmode))
        l2=l2[jj];left=left[:,jj]
        denom=np.sum(left*right,axis=0)
        resL=np.abs(lam-l2)
        resR=np.array([np.linalg.norm(self.advance(c)-c*z) for c,z in zip(right.T,lam)])
        if max(resL.max(),resR.max())>1e-6 or np.min(abs(denom))<1.e-12:raise ArithmeticError((resL,resR,denom))
        weight=(self.gradient()@right)*(left.T@self.b)/denom
        ids=np.argsort(-abs(lam))
        return lam[ids],weight[ids],resL.max(),resR.max()
def mode_gain(tau,L,h):
    return np.exp(-h/tau)*np.expm1(-L/tau)**2
def tau_max(L,h):return L/np.log1p(2*L/h) if h>0 else 0.
def order_transfer(T,H,L,c=None):
    c=T.gradient() if c is None else c
    profile=[0.]
    vec=np.zeros(T.n)
    for i in range(max(H)+2*L):
        vec=T.advance(vec,1.)
        profile.append(c@vec)
    y=np.array(profile)
    return np.array([-y[h+2*L]+2*y[h+L]-y[h] for h in H]),y
def direct(m,state,u,H,L,step=1e-4):
    udrive=np.r_[np.full(L,-step),np.full(L,step),np.zeros(max(H))]
    engine=Native(m,has_simd())
    ts=np.array(H)+2*L
    A,B=[engine.trace(u+j,state,times=ts)[1] for j in (udrive,-udrive)]
    def cm(v):return v.P@m.x/v.P.sum()
    return np.array([(cm(A[i])-cm(B[i]))/(2*step) for i in ts])
def steady(m,u=0.,start=0,cycles=2400,extra=800,max_cycles=16000,tol=1e-12):
    engine=Native(m,has_simd())
    now=cycles
    state=engine.run(np.full(cycles,u))
    while True:
        out=m.advance(state,u)
        res=np.linalg.norm(compress(state)-compress(out),ord=1)
        if res<tol or now>=max_cycles:return state,now,res
        state=engine.run(np.full(extra,u),state)
        now+=extra
def verify():
    nums=[]
    for cfg in [Food(),Food(9,1.),Food(5,.25,'linear')]:
        w=replace(BASELINE,selection=.88)
        m=Population(w,Box(10,7,5,7),cfg)
        z=m.run(np.linspace(.25,-.5,20))
        u=.42
        t=Tangent(m,z,u)
        rng=np.random.default_rng(1803)
        for k in range(6):
            v=compress(z)*rng.normal(size=t.n)
            delta=rng.uniform(-1.,1.)
            eta=rng.normal(size=t.n)
            r=t.advance(v,delta)
            g,d=t.pull(eta)
            dual=abs((eta@r)-(g@v+d*delta))
            def step(h):return compress(m.advance(expand(m,compress(z)+h*v),u+h*delta))
            dx=(step(2e-5)-step(-2e-5))/(4e-5)
            err=np.linalg.norm(dx-r)/np.linalg.norm(r)
            nums.append(dict(guilds=cfg.bins,moment=cfg.moment,case=k,dual=dual,fd=err))
            assert dual<1.e-10 and err<1.e-7
    return nums
if __name__=='__main__':
    import time
    print('verification',max(x['fd'] for x in verify()))
    for food in [Food(),Food(11,1.)]:
        m=Population(BASELINE,COARSE,food)
        start=time.perf_counter()
        s,cy,err=steady(m)
        t=Tangent(m,s)
        v,rr=t.susceptibility()
        lam,w,el,er=t.modal()
        h=np.array([0,40,160,600])
        true,y=order_transfer(t,h,70)
        real=direct(m,s,0.,h,70)
        pred=((lam**h[:,None])*((1-lam**70)**2*w/(1-lam))).sum(1)
        print(food,cy,err,rr,t.gradient()@v,round(time.perf_counter()-start,3))
        print(lam)
        print(np.round(np.c_[true,real,pred.real],6))
