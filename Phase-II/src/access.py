"""AX. Conditional access along prescribed mass, head and leg routes."""
from middle import *
from fractions import Fraction as Fr
from scipy.linalg import solve_banded
from scipy.optimize import minimize_scalar
from variation import reference
from hidden import engine
from numpy.polynomial.legendre import leggauss
import math
AX=OUT/'access'
D=1.20
STYLES=('ends','partial','log','arithmetic')
@lru_cache(maxsize=1)
def sd():return reference()[0]
def route(a,bend=0.,where='leg'):
    x=np.atleast_1d(a)
    offset=bend*np.sin(np.pi*x/D)
    offset=np.where((x==0.)|(x==D),0.,offset)
    return np.column_stack([-x,(-offset if where=='head' else x*0.),(offset if where=='leg' else x*0.)])
def motion(body,rate,metric):
    if metric=='mass':return np.full(len(body)-2,rate)
    scale=sd() if metric=='avian' else np.ones(3)
    d=np.diff(body,axis=0)/scale
    lengths=(d*d).sum(1)
    return rate*d[0,0]**2/(.5*(lengths[1:]+lengths[:-1]))
def multiply(x,mu):
    return (1.-mu)*x+.5*mu*(np.r_[0.,x[:-1]]+np.r_[x[1:],1.])
def linear(u,m,mu,b,adj=False):
    # Jacobian of -log(1-u) - m (Pu + b0), with absorbing boundaries.
    r=-.5*m*mu
    v=np.empty((3,len(u)))
    v[1]=1./(1.-u)-m*(1.-mu)
    v[0,0]=v[2,-1]=0.
    v[0,1:]=r[1:] if adj else r[:-1]
    v[2,:-1]=r[:-1] if adj else r[1:]
    return solve_banded((1,1),v,b,check_finite=False)
def hit(g,mu,full=False):
    m=np.exp(g)
    if np.isscalar(mu):mu=np.full(len(m),mu)
    assert 0.<mu.min() and mu.max()<=1. and len(g)==len(mu)
    # Upper solution followed by monotone Newton steps.
    u=-np.expm1(-m);err=np.inf
    for j in range(100):
        rhs=u/(1.-u)+np.log1p(-u)
        k=u<.001
        v=u[k]
        rhs[k]=v*v*(.5+v*(2./3.+v*(.75+v*(.8+v*(5./6.+v*(6./7.))))))
        rhs[-1]+=.5*mu[-1]*m[-1]
        h=linear(u,m,mu,rhs)
        if not np.all((h>0.)&(h<1.)):raise ArithmeticError('unresolved access')
        err=np.max(abs(u/h-1.))
        u=h
        if err<2.e-11:break
    if j==99:raise ArithmeticError(('newton',err))
    w=m*multiply(u,mu)
    e=np.max(abs(-np.expm1(-w)/u-1.))
    if e>1.e-10:raise ArithmeticError(('access',e))
    if not full:return u[0]
    et=np.zeros(len(u));et[0]=1.
    k=linear(u,m,mu,et,True)*w/u[0]
    assert k.min()>=0.
    return u,k,j+1,e
def enclose(g,mu,tag):
    # Proof for the given floating-point input rates, converted to exact rationals.
    # For 0<v<1, sum_{1..B} v^j/j <= -log(1-v)
    # <= sum + v^(B+1) / [(B+1)(1-v)]. Isolate a sub- and supersolution.
    u,k,it,e=hit(g,mu,True)
    m=np.exp(g)
    h=linear(u,m,mu,u)
    assert np.min(h)>0.
    h/=max(h/u)
    rows=[]
    for eps in (2.e-8,2.e-7,2.e-6):
        ok=True;allv=[]
        for sign in (-1,1):
            v=u+sign*h*eps
            rr=[Fr(0)]+[Fr(float(z)) for z in v]+[Fr(1)]
            for i,(r,l,p) in enumerate(zip(rr[1:-1],m,mu),1):
                f=Fr(float(l));pr=Fr(float(p))
                w=f*((1-pr)*r+pr*(rr[i-1]+rr[i+1])/2)
                t=Fr(0);base=r;B=48
                for j in range(1,B+1):t+=base/j;base*=r
                rem=base/((B+1)*(1-r))
                gap=(w-t-rem) if sign<0 else (t-w)
                if gap<=0:ok=False;break
            allv.append(v)
            if not ok:break
        if ok:break
    if not ok:raise ArithmeticError('rational check')
    for i,(v,a,b) in enumerate(zip(u,*allv)):
        rows.append(dict(tag=tag,i=i+1,mean_hex=float(m[i]).hex(),mu_hex=float(mu[i]).hex(),
            lower=float(a).hex(),upper=float(b).hex(),solution=v,k=k[i],terms=B))
    return rows,(allv[1][0]-allv[0][0])/u[0]
def lineage(a,H,y,cap):
    r=resident(a,y,table(a)[None],cap)[1]
    def growth(body):
        v=H.full(a,body)[:,:2*a.n+2]
        return logfit(a,v,y,r)
    return growth
def test_one(a,H,y,cap,d,rate,bend,where,metric='mass',validate=False):
    x=np.linspace(0.,D,int(round(D/d))+1)
    body=route(x,bend,where)
    mu=motion(body,rate,metric)
    g=lineage(a,H,y,cap)(body)
    assert abs(g[0])<1.e-10
    u,k,it,err=hit(g[1:-1],mu,True)
    res=dict(law=H.shape,step=d,mu=rate,metric=metric,route=where if bend else 'straight',bend=bend,
         min_mu=mu.min(),variance=d*d*rate,target=g[-1],worst=g[1:].min(),first=g[1],trough_kg=M0*np.exp(-x[1:][g[1:].argmin()]),
         probability=u[0],from_birth=.5*rate*u[0],expected_attempts=1./u[0],iterations=it,residual=err,largest_k=k.max(),
         critical_kg=M0*np.exp(-x[k.argmax()+1]),all_positive=int(g[1:].min()>0.))
    if validate:
        v=engine(a,H,False).m.evaluate(body)
        p=resident(a,y,table(a)[None],cap)[1]
        gs=logfit(a,v[:,:2*a.n+2],y,p)
        res['scalar_error']=abs(g-gs).max()
        res['scalar_relative']=abs(hit(gs[1:-1],mu)/u[0]-1.)
        assert res['scalar_error']<2.e-12 and res['scalar_relative']<5.e-8
    return res,g[1:-1],mu
def direct_check(g,mu):
    m=np.exp(g)
    lower=np.zeros_like(g);upper=np.ones_like(g)
    # Decouple fixed boundaries for both iterations.
    v=np.stack([lower,upper])
    err=np.inf
    for j in range(1,800001):
        a=(1.-mu)*v
        a[:,:-1]+=.5*mu[:-1]*v[:,1:]
        a[:,1:]+=.5*mu[1:]*v[:,:-1]
        a[:,-1]+=.5*mu[-1]
        v=-np.expm1(-m*a)
        if j%512==0 and v[0,0]>0.:
            err=(v[1,0]-v[0,0])/v[0,0]
            if err<1.e-7:break
    return dict(steps=j,lower=v[0,0],upper=v[1,0],direct_width=err)
def integrated(ga,gb,mu,tag):
    a=hit(ga,mu);b=hit(gb,mu);s=math.log(b/a)
    last=None
    for n in [16,32,64,128,256,512,1024]:
        t,w=leggauss(n)
        yy=np.zeros_like(ga)
        for v,r in zip((1.+t)/2,w/2):
            _,k,_,_=hit(ga*(1.-v)+gb*v,mu,True)
            yy+=r*k
        q=yy*(gb-ga)
        err=abs(sum(q)-s)
        change=np.inf if last is None else np.max(abs(q-last))
        if err<1.e-7 and change<1.e-7:break
        last=q
    assert err<2.e-6 and change<2.e-6,(tag,n,err,change)
    kg=M0*np.exp(-np.linspace(0.,D,len(q)+2)[1:-1])
    focus=(kg>=3000)&(kg<=6000)
    records=[dict(test=tag,ordinal=i+1,kg=k,log_left=g,log_right=h,weight=w,term=a) for i,(k,g,h,w,a) in enumerate(zip(kg,ga,gb,yy,q))]
    return dict(test=tag,n=n,left=a,right=b,gain=b/a,log_gain=s,total=q.sum(),residual=err,refinement=change,focus=q[focus].sum(),
          mid_fraction=abs(q[focus]).sum()/abs(q).sum()),records
def main():
    ax=[];det=[];terms=[];totals=[];cert=[];fixed=[]
    for style in STYLES:
        a=spec(style=style);z,y,cap=anchor(a)
        for H in HS:
            for d in [.01,.02,.04,.06,.1]:
                for t,rate in [('fixed',.01),('v1',1.e-6/d**2),('v10',1.e-5/d**2)]:
                    r,g,v=test_one(a,H,y,cap,d,rate,0.,'leg',validate=(t=='fixed'))
                    ax.append(dict(style=style,kind=t,f=z['f'],**r))
                    if style=='ends' and t=='fixed' and d in [.01,.02,.10]:
                        chk,w=enclose(g,v,f'{H.shape}_{d}');cert+=chk
                        if d==.02:fixed.append(dict(style=style,law=H.shape,step=d,probability=r['probability'],exact_width=w,**direct_check(g,v)))
            for side in ('leg','head'):
                for angle in [-.04,-.02,-.01,0.,.005,.01,.02,.04]:
                    for metric in ['mass','avian','uniform']:
                        r,g,v=test_one(a,H,y,cap,.02,.01,angle,side,metric)
                        det.append(dict(style=style,f=z['f'],where=side,**r))
        if style=='ends':
            def curve(H,f=0.,which='leg'):return test_one(a,H,y,cap,.02,.01,f,which)
            r,g,v=curve(HS[0])
            for tag,h in [('straight',curve(HS[1])[1]),('head',curve(HS[0],.02,'head')[1]),('leg',curve(HS[0],.02,'leg')[1])]:
                t,c=integrated(g,h,v,tag)
                totals.append(t);terms.extend(c)
                if tag!='straight':cert.extend(enclose(h,v,tag)[0])
    for name,vals in [('grid',ax),('detours',det),('integral',totals),('contributions',terms),('rational',cert),('iteration',fixed)]:
        pd.DataFrame(vals).to_csv(AX/(name+'.csv'),index=False)
    a=pd.DataFrame(ax)
    d=pd.DataFrame(det)
    print(a.query("kind=='fixed' and step==.02")[['style','law','worst','target','probability','iterations','scalar_relative']].to_string(index=False))
    print(d.query("style=='ends' and law=='low' and metric=='mass'")[['where','bend','worst','target','probability']].to_string(index=False))
    print(pd.DataFrame(totals).to_string(index=False))
    print(pd.DataFrame(fixed).to_string(index=False))
if __name__=='__main__':
    AX.mkdir(exist_ok=True)
    main()
