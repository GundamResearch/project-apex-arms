"""CI. Independent likelihoods for an external real-world behavioural comparison.
No R runtime. Source columns remain as deposited. All log likelihoods include constants.
"""
from io_apex import *
from scipy.special import gammaln,digamma
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
import numpy as np,pandas as pd
from time import perf_counter
from itertools import product
FISH=OUT/'behaviour'/'acara'
DB=INPUT/'behaviour'/'pnas.2117858119.sd01.csv'
ID='Acara_ID'
CODES={'L':'SBL_cm','T':'Trial','A':'Prey_escape_angle_deg','V':'Maximum_approach_speed_cm_s','D':'Reaction_distance_cm'}
# Target AICc and differences to the top model in the two article tables, for numerical audit only.
G1={'A U AU':(2222.3,0.),'T A U AT TU AU ATU':(2226.2,3.94),'T':(2226.6,4.32),'':(2227.6,5.28),
 'T U':(2228.2,5.96),'T U TU':(2229.1,6.81),'A':(2229.5,7.28),'A U':(2231.2,8.91)}
G2={'V A':(791.8,0.),'V':(792.4,.65),'V A AV':(793.9,2.08),'V U VU':(796.0,4.20),'A':(839.7,47.83),
 '':(839.7,47.87),'A U':(841.8,49.94),'T':(841.8,49.97),'A U AU':(843.5,51.65),'T U':(843.9,52.08),
 'T U TU':(844.9,53.10),'T A U AT TU AU ATU':(850.7,58.85)}
def data():
    assert sha(DB)=='ac51fc48775cc55c29491771dbbc1f7e328c5bb3f59bce340f958459b9a0d7ec'
    d=pd.read_csv(DB)
    assert len(d)==540 and d[ID].nunique()==27 and d.Group.nunique()==7
    assert (d.groupby(ID).size()==20).all() and d[[ID,'Trial']].drop_duplicates().shape[0]==540
    assert (d.groupby(ID).Treatment.nunique()==1).all()
    q=d[d.Heading_towards_prey==1].copy()
    z=q[q.Capture_Latency<10].copy()
    assert len(q)==363 and q[ID].nunique()==25 and len(z)==325 and z[ID].nunique()==23
    assert q.Capture_Latency.min()>0. and q.Capture_Latency.notna().all()
    return d,q,z
def scale(x):return (x-x.mean())/x.std(ddof=1)
def components(d,form,gamma=False,standard=None,trial=None,custom=None):
    q={k:d[c].to_numpy(dtype=float) for k,c in CODES.items()}
    if standard is None:covariates={k:scale(w) for k,w in q.items()}
    else:covariates={k:(w-standard[c].mean())/standard[c].std(ddof=1) for (k,c),w in zip(CODES.items(),q.values())}
    covariates['U']=(d.Treatment.to_numpy()=='U').astype('d')
    if custom is not None:covariates.update(custom)
    names=['1','D' if gamma else 'L']+form.split()
    X=np.stack([np.ones(len(d))]+[np.prod([covariates[c] for c in word],axis=0) for word in names[1:]],1)
    y=d.Capture_Latency.to_numpy() if gamma else q['V']
    if trial is None:trial=covariates['T']
    assert np.isfinite(X).all() and np.isfinite(y).all()
    Z0=pd.get_dummies(d['Group'],dtype=float).to_numpy()
    Z1=pd.get_dummies(d[ID],dtype=float).to_numpy()
    return np.ascontiguousarray(X),np.array(y),Z0,Z1,Z1*trial[:,None],names
def logdet(a):return 2.*np.log(np.diag(a[0])).sum()
class Design:
    def __init__(self,d,form,gamma=False,**kw):
        self.X,self.y,self.G,self.F,self.T,self.names=components(d,form,gamma,**kw)
        self.n,self.p=self.X.shape;self.g=self.G.shape[1];self.f=self.F.shape[1]
        self.r=self.g+2*self.f;self.df=self.p+5;self.form=form
        self.eye=np.eye(self.r)
    def random(self,sd):
        g,a,b,c=sd
        return np.concatenate((self.G*g,self.F*a+self.T*b,self.T*c),axis=1)
    def pull(self,grad):
        i=self.g;j=i+self.f
        q=grad[:,i:j]
        return np.array([(grad[:,:i]*self.G).sum(),(q*self.F).sum(),(q*self.T).sum(),(grad[:,j:]*self.T).sum()])
    def aicc(self,nll):
        k,n=self.df,self.n
        return 2*nll+2*k+2*k*(k+1)/(n-k-1)
    def fit(self,init=None,nstarts=2):
        runs=[]
        for guess in ([init] if init is not None else self.starts[:nstarts]):
            a=minimize(self.objective,np.array(guess),jac=True,method='BFGS',options={'gtol':1.e-7,'maxiter':300})
            if not np.isfinite(a.fun):continue
            runs.append(a)
        a=min(runs,key=lambda r:r.fun)
        v,gr=self.objective(a.x)
        self.solution=a.x;self.likelihood=v;self.gradient=np.max(abs(gr))
        g=self.solution[-4:]
        self.result=dict(form=self.form or 'base',n=self.n,fish=self.f,groups=self.g,df=self.df,lik=-v,aicc=self.aicc(v),
          gradient=self.gradient,iterations=int(a.nit),restart_gap=max(r.fun for r in runs)-a.fun,
          group_sd=abs(g[0])*self.base,fish_sd=abs(g[1])*self.base,slope_sd=np.hypot(*g[-2:])*self.base,
          covariance=g[1]*g[2]*self.base**2,scale=self.dispersion)
        return self
class Gaussian(Design):
    """Exact Gaussian likelihood via a low-rank determinant and Woodbury solve."""
    def __init__(self,d,form,reml=False,**kw):
        super().__init__(d,form,False,**kw)
        self.reml=reml
        self.starts=[[.20,.70,-.10,.2],[.55,.40,.2,.5]]
    def objective(self,u):
        Z=self.random(u)
        H=cho_factor(self.eye+Z.T@Z,check_finite=False)
        ZH=cho_solve(H,Z.T,check_finite=False).T
        W=self.X-Z@(ZH.T@self.X)
        info=cho_factor(self.X.T@W,check_finite=False)
        cov=cho_solve(info,np.eye(self.p),check_finite=False)
        beta=cov@(W.T@self.y)
        res=self.y-self.X@beta
        y=res-Z@(ZH.T@res)
        N=self.n-self.p if self.reml else self.n
        v=y@res/N
        ans=.5*(N*(np.log(v)+np.log(2*np.pi)+1)+logdet(H))
        z=ZH-np.outer(y,y@Z)/v
        if self.reml:
            ans+=.5*logdet(info)
            z-=W@cov@(W.T@Z)
        self.base=np.sqrt(v);self.dispersion=self.base;self.beta=beta;self.covariance=cov*v
        return ans,self.pull(z)
    def direct(self,u):
        Z=self.random(u)
        A=cho_factor(np.eye(self.n)+Z@Z.T)
        W=cho_solve(A,self.X)
        B=cho_factor(self.X.T@W)
        res=self.y-self.X@cho_solve(B,W.T@self.y)
        N=self.n-self.p if self.reml else self.n
        var=res@cho_solve(A,res)/N
        return .5*(N*(np.log(var)+np.log(2*np.pi)+1)+logdet(A)+(logdet(B) if self.reml else 0.))


class Gamma(Design):
    """Log-link Gamma GLMM. Independent white random effects, shape exp(s).
    Minimize the negative Laplace log likelihood, differentiating the mode
    implicitly. A zero inverse scale is not an allowed dispersion.
    """
    def __init__(self,d,form,**kw):
        super().__init__(d,form,True,**kw)
        self.logy=np.log(self.y)
        b=np.linalg.lstsq(self.X,self.logy,rcond=None)[0]
        b[0]+=.15
        self.starts=[np.r_[b,1.,.15,.29,-.07,.10],np.r_[b,.4,.07,.24,.04,.22]]
        self.base=1.
    def conditional(self,v,Xb,Z,k):
        l=Xb+Z@v-self.logy
        return k*(l+np.exp(-l)).sum()+.5*(v@v)
    def mode(self,xb,Z,k):
        v=np.zeros(self.r)
        for it in range(75):
            h=xb+Z@v-self.logy
            w=k*np.exp(-h);t=k-w
            d=v+Z.T@t
            H=cho_factor(self.eye+(Z.T*w)@Z,check_finite=False)
            if np.max(abs(d))<2.e-10:break
            step=cho_solve(H,d,check_finite=False)
            dec=step@d
            if dec<1.e-10:
                v-=step
                if dec<1.e-26:break
                continue
            l=k*h.sum()+w.sum()+.5*(v@v)
            factor=1.
            while self.conditional(v-factor*step,xb,Z,k)>l-.01*factor*dec and factor>2**-24:factor*=.5
            v-=factor*step
        if it>72:raise ValueError('mode did not converge')
        return v,h,w,t,H,np.abs(d).max()
    def objective(self,u):
        b=u[:self.p];logk=u[self.p]
        Z=self.random(u[-4:]);k=np.exp(logk)
        xb=self.X@b
        if max(np.abs(xb).max(),abs(logk),max(abs(u[-4:])))>40.:
            return 1.e6+u@u,2*u
        v,h,w,t,H,norm=self.mode(xb,Z,k)
        self.mode_error=norm;self.latent=v
        # Gamma density with mean exp(xb+Zv), shape k. Standard normals'
        # normalising constants cancel the corresponding Laplace factor.
        ans=self.n*(gammaln(k)-k*logk)+self.logy.sum()+k*h.sum()+w.sum()+.5*(v@v+logdet(H))
        J=cho_solve(H,Z.T,check_finite=False).T
        cost=.5*w*np.einsum('ij,ij->i',Z,J)
        adjoint=J.T@cost;shift=Z@adjoint
        dx=t-cost+w*shift
        dz=dx[:,None]*v+J*w[:,None]+t[:,None]*adjoint
        dk=k*(self.n*(digamma(k)-logk-1.)+h.sum())+w.sum()+cost.sum()+shift@t
        self.beta=b.copy();self.dispersion=k
        return ans,np.r_[self.X.T@dx,dk,self.pull(dz)]
    def sem(self):
        # Central differences of the score give the observed information.
        u=self.solution.copy();K=[]
        for delta in np.eye(len(u))*1.e-5:
            K.append((self.objective(u+delta)[1]-self.objective(u-delta)[1])/2.e-5)
        self.objective(u)
        K=np.array(K)
        self.hess_error=float(np.max(abs(K-K.T)))
        K=(K+K.T)/2.
        self.min_information=np.linalg.eigvalsh(K).min()
        self.covariance=np.linalg.inv(K)[:self.p,:self.p]
        return self
    def direct(self,u):
        # Separate maximum via generic BFGS, likelihood via scipy.stats.gamma.
        from scipy.stats import gamma
        k=np.exp(u[self.p]);Z=self.random(u[-4:])
        def profile(v):
            eta=self.X@u[:self.p]+Z@v
            ll=-gamma.logpdf(self.y,k,scale=np.exp(eta)/k).sum()+.5*(v@v)
            grad=v+Z.T@(k*(1.-self.y/np.exp(eta)))
            return ll,grad
        a=minimize(profile,np.zeros(self.r),jac=True,method='BFGS',options={'gtol':5.e-9})
        expected=np.exp(self.X@u[:self.p]+Z@a.x)
        eig=np.linalg.svd(Z*np.sqrt(k*self.y/expected)[:,None],compute_uv=False)
        return a.fun+np.log1p(eig**2).sum()/2.
def gradient_check(q,at):
    eps=1.e-5;E=np.eye(len(at))*eps
    d=q.objective(at)[1]
    f=lambda t:q.objective(t)[0]
    num=np.array([(f(at-2*e)-8*f(at-e)+8*f(at+e)-f(at+2*e))/(12*eps) for e in E])
    q.objective(q.solution)
    return float(np.max(abs(num-d)/np.maximum(1.,abs(num))))
def coefficients(a):
    return {k:(float(u),float(w)) for k,u,w in zip(a.names,a.beta,np.sqrt(np.diag(a.covariance)))}
if __name__=='__main__':
    before=perf_counter();d,q,z=data()
    for cls,grid,frame in [(Gaussian,G1,q),(Gamma,G2,z)]:
        for f,(target,_) in grid.items():
            a=cls(frame,f).fit()
            print(f,round(a.result['aicc'],5),round(a.result['aicc']-target,4),round(a.gradient,7),round(a.result['restart_gap'],5),flush=True)
            if f==list(grid)[0]:
                if cls==Gamma:a.sem()
                print(coefficients(a))
                print('direct',a.direct(a.solution)-a.likelihood,'score',gradient_check(a,a.solution+.02))
    print('s',perf_counter()-before)
