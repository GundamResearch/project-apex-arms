"""BL4. Above 29 y an unbracketed raw moment has a simple analytic tail.
This diagnostic has no bearing on the existence proof for stationary schedules.
"""
from life_sim import *
from scipy.special import betainc,ndtr,ndtri,betaincinv,logsumexp,gammaln
from scipy.optimize import brentq
from scipy.integrate import quad
D4=L/'mixture'
LAST=28
LEVEL=29.
def onset(style,model_sd=1.):
    dates=np.arange(1,24)
    k={'round':.5,'floor':0.,'ceil':1.}[style]
    lo=(dates-k-15.5)*norm.ppf(.975)/(1.5*model_sd)
    hi=(dates+1.-k-15.5)*norm.ppf(.975)/(1.5*model_sd)
    v=np.where(lo>0.,ndtr(-lo)-ndtr(-hi),ndtr(hi)-ndtr(lo))
    return dates,v/v.sum()
class Mixed:
    def __init__(self,style='round',n=15,sd=1.):
        self.s,self.w=onset(style,sd)
        assert abs(self.w.sum()-1)<1.e-14
        self.mu=7090.
        self.sd=1985.*sd/norm.ppf(.975)
        self.drop=ndtr(-self.mu/self.sd)
        self.alpha=-999.+1999.*2.**(-n-1)
        self.ceiling=LAST*np.exp(1999.*2.**(-n-1))
        assert self.ceiling<LEVEL
        self.coeff=np.zeros((4,len(self.s)))
        self.xy=np.arange(29)*surv(self.alpha,28,.001)
        self.frac=np.maximum(0.,(np.arange(29)-self.s[:,None])/(LAST-self.s[:,None]))
        for i,t in enumerate(self.s):
            for j,form in enumerate(MODE[:4]):
                if j!=1:self.coeff[j,i]=np.dot(self.xy,schedule(28,t,1.,form))
        self.coeff[1]=self.coeff[0]
        self.minimum_mass=(.001/10.**.927)**(1./.362)
    def level(self,x):
        if x<LEVEL:raise ValueError(x)
        a=x/self.coeff
        y=a[1]
        for _ in range(6):
            q=np.exp(np.log(.001/y[:,None])*self.frac)
            factor=1.-q
            f=y*(factor@self.xy)-x
            df=(factor+self.frac*q)@self.xy
            y-=f/df
        assert float(np.max(np.abs(y*((1.-np.exp(np.log(.001/y[:,None])*self.frac))@self.xy)-x)))<1.e-10
        assert a.min()>.001
        return (a/10.**.927)**(1./.362)
    def components(self,x):
        z=(self.level(x)-self.mu)/self.sd
        c=np.where(z<0,ndtr(z)-self.drop,(1.-self.drop)-ndtr(-z))/(1.-self.drop)
        sf=ndtr(-z)/(1.-self.drop)
        return c@self.w,sf@self.w
    def half(self,x):
        c,s=self.components(x)
        return (c[0]+c[1]-s[2]-s[3])/4.
    def quant(self,p):
        return self.at_delta(p-.5)
    def at_delta(self,h):
        return brentq(lambda x:self.half(x)-h,LEVEL,140.,xtol=5.e-13)
    def audit(self):
        err=0.;n=0
        for x in [29.,31.,33.,38.5,44.,46.,62.]:
            m=self.level(x)
            for i,t in enumerate(self.s):
                for j,mode in enumerate(MODE[:4]):
                    b=schedule(28,t,annual(m[j,i],'Reptile'),mode)
                    s=legacy(b,eps=.1)
                    n+=1
                    loc=float(np.dot(np.arange(29)*surv(s,28,.001),b))
                    assert abs(s-self.alpha)<1.e-12
                    err=max(err,abs(x-loc))
        return dict(n=n,abs_error=err,minimum_mass=self.minimum_mass,ceiling=self.ceiling,shape=self.alpha)
def interval(mix,n):
    assert n%2==0
    k=n//2
    x=betaincinv(k,k+1.,.025)
    return mix.quant(x),mix.quant(1.-x)
def scale_summary():
    for method in ['round','ceil','floor']:
        m=Mixed(method)
        print(method,m.audit())
        print('median',m.quant(.5),'range',interval(m,1000000))
        for g in (33.,37.,38.5,40.,44.,46.):
            print(g,round(m.half(g)*1.e6,6),m.components(g)[0][:2]*1.e6,m.components(g)[1][2:]*1.e6)
if __name__=='__main__':scale_summary()
