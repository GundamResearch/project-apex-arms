"""CI2. Adaptive Gauss-Hermite checks at the fitted group variance boundary."""
from acara import *
from scipy.special import roots_hermitenorm,logsumexp
from functools import lru_cache
@lru_cache(maxsize=10)
def grid(n):
    x,w=roots_hermitenorm(n)
    z=np.stack(np.meshgrid(x,x),-1).reshape(-1,2)
    return z,np.log(np.outer(w,w).ravel()/(2.*np.pi))+.5*(z*z).sum(1)
def reduced(u):return np.delete(u,-4)
def full(u):return np.insert(u,len(u)-3,0.)
class Integral:
    def __init__(self,model):
        self.m=model
        assert model.result['group_sd']<1.e-6
        self.ix=[np.flatnonzero(mask) for mask in model.F.T]
        self.index=np.array([np.argmax(model.G[v[0]]) for v in self.ix])
        self.t=model.T.sum(1)
    def evaluate(self,u,n):
        m=self.m
        b=u[:m.p];k=np.exp(u[m.p]);w=u[-3:]
        xb=m.X@b
        Z=m.random(np.r_[0.,w])
        v,_,_,_,_,err=m.mode(xb,Z,k)
        # The global solve is block diagonal at zero group variance.
        x,c=grid(n)
        g=np.zeros_like(u)
        value=0.
        slope=np.zeros(m.g);hessian=0.
        for q,i in enumerate(self.ix):
            mid=v[[m.g+q,m.g+m.f+q]]
            D=Z[i][:,[m.g+q,m.g+m.f+q]]
            a=xb[i]-m.logy[i]
            u0=a+D@mid
            L=np.linalg.cholesky(np.eye(2)+D.T@((k*np.exp(-u0))[:,None]*D))
            y=mid+x@np.linalg.inv(L)
            h=a+y@D.T
            r=k*np.exp(-h)
            cost=k*h.sum(1)+r.sum(1)+.5*np.sum(y*y,1)
            logmass=logsumexp(c-cost)
            value+=np.log(np.diag(L)).sum()-logmass
            post=np.exp(c-cost-logmass)
            # Average analytic complete-data scores, not derivatives of the proposal.
            resid=k-r
            s=resid.sum(1)
            gt=post@s
            slope[self.index[q]]+=gt
            hessian+=post@(s*s-r.sum(1))-gt**2
            g[:m.p]+=(post@resid)@m.X[i]
            g[m.p]+=post@(k*h.sum(1)+r.sum(1))
            grad=post[:,None]*resid
            g[-3]+=y[:,0]@grad.sum(1)
            g[-2:]+=y.T@(grad@self.t[i])
        value+=m.n*(gammaln(k)-k*u[m.p])+m.logy.sum()
        g[m.p]+=m.n*k*(digamma(k)-u[m.p]-1.)
        self.boundary_score=.5*(slope@slope+hessian) # positive favours variance > 0
        return value,g
    def fit(self,n):
        m=self.m;a=reduced(m.solution)
        r=minimize(lambda u:self.evaluate(u,n),a,method='BFGS',jac=True,options={'gtol':2.e-7,'maxiter':200})
        self.solution=r.x
        assert max(abs(r.jac))<2.e-4
        return r
def run_ci2():
    FISH.mkdir(exist_ok=True,parents=True)
    _,q,z=data()
    records=[];coefs=[]
    for form in G2:
        a=Gamma(z,form).fit()
        y=Integral(a);theta=reduced(a.solution)
        err1=y.evaluate(theta,1)[0]-a.objective(full(theta))[0]
        assert abs(err1)<1.e-9
        r=y.fit(17)
        s9,g9=y.evaluate(r.x,9);s25,g25=y.evaluate(r.x,25)
        d17=max(abs(g25-r.jac));err25=abs(r.fun-s25)
        assert err25<1.e-6 and d17<1.e-4
        df=a.df-1
        fixed=2*s25+2*df+2*df*(df+1)/(len(z)-df-1)
        qdict=dict(model=form or 'base',n=len(z),laplace=a.result['aicc'],integrated=a.aicc(s25),reduced_aicc=fixed,
           score_group=y.boundary_score,one_point_error=abs(err1),nine_node_diff=abs(s9-s25),seventeen_node_diff=err25,
           gradient=max(abs(g25)),gradient_error=d17,max_beta_change=max(abs(r.x[:a.p]-a.beta)))
        records.append(qdict)
        for i,k in enumerate(a.names):coefs.append(dict(model=form or 'base',name=k,laplace=a.beta[i],integrated=r.x[i]))
        print(form,round(qdict['integrated'],5),round(qdict['score_group'],3),err25,flush=True)
    frame=pd.DataFrame(records)
    for key in ['laplace','integrated','reduced_aicc']:
        for r,row in enumerate(records):
            row[key+'_delta']=row[key]-frame[key].min()
            row[key+'_rank']=int(frame[key].rank()[r])
    dump(FISH/'integration.csv',records);dump(FISH/'integration_coef.csv',coefs)
    return records
if __name__=='__main__':run_ci2()
