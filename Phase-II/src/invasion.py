"""AN. Invasion fitness on a constrained path through a singular mass.
Separate ecology solver with deterministic, faithful copies and no mutation.
"""
from io_apex import *
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.optimize import root
from dataclasses import dataclass,replace,asdict
from functools import lru_cache
from hidden import Hidden,components_3,Factorization,BASELINE,basis,designs,collect_shapes,GRID,envelope,split_mean
from axes import differential
from population import Food
from mechanics import M0
from identified import equilibrate
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import sys,os
DEST=OUT/'invasion'
SEEDS=[864881909+2113*i for i in range(8)]
X=np.array([1.,0.,0.])
def spec(w=BASELINE,style='ends'):
    food=designs()[style] if isinstance(style,str) else style
    return Factorization(basis(w,food))
def cap_at(a,f):
    return a.m.K(float(logit(f)-logit(a.w.heavy)))
def spread(a,H,values,direction=X):
    return H.full(a,np.atleast_1d(np.asarray(values))[:,None]*direction)[:,:2*a.n+2]
def table(a):return a.reference[:2*a.n+2]
def resident(a,y,tab,cap):
    """Map for any fixed number of residents. Leading axes represent separate trials."""
    w=a.w;m=a.m;Q=a.n;k=len(tab)
    A=tab[:,:Q];E=tab[:,Q:2*Q];cost,H=tab[:,2*Q:].T
    N=y[...,:k];stock=y[...,k:]
    den=1.+w.interference*N.sum(axis=-1,keepdims=True)+(stock@E.T)/H
    hz=(N/den)@A
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        ratio=np.divide(-np.expm1(-hz),hz,out=np.ones_like(hz),where=hz!=0)
        pay=stock*ratio
        R=(pay@E.T)/(cost*den)
        fit=w.survival+(1.-w.survival)*R**w.selection
        left=(stock*np.exp(-hz)).reshape(*y.shape[:-1],m.G,m.n)
        after=left*m.growth/(1.+m.k*left.sum(-1)/cap)[...,None]
        out=(1.-w.immigration)*after@m.T[3]+w.immigration*cap[:,None]*m.src
    return np.concatenate([N*fit,out.reshape(*y.shape[:-1],Q)],axis=-1),pay,fit
def logfit(a,mut,env,pay,k=1):
    Q=a.n;w=a.w
    E=mut[:,Q:2*Q];cost,H=mut[:,2*Q:].T
    den=1.+w.interference*env[...,:k].sum(-1,keepdims=True)+(env[...,k:]@E.T)/H
    return np.log(w.survival+(1.-w.survival)*((pay@E.T)/(cost*den))**w.selection)
def basejet(a,rho,vec):
    u,v,search,load,cap,e=differential(a,vec)
    P=np.exp(-a.t);Q=np.exp(a.t-a.s)
    log=search+(1-rho)*((1-P)*u+(1-Q)*v)
    return table(a)*np.r_[log,log+e,load,cap]
def analytic_g(a,data,q1,P,pay,k=1):
    Q=a.n;w=a.w;d=data[Q:2*Q];C,H=data[2*Q:];e=q1[Q:2*Q];C1,H1=q1[2*Q:]
    stock=P[...,k:];n=P[...,:k].sum(-1);v=pay@d
    den=1.+w.interference*n+(stock@d)/H
    dden=stock@(e-d*(H1/H))/H
    term=(1.-w.survival)*(v/(den*C))**w.selection
    return (pay@e/v-dden/den-C1/C)*w.selection*term/(w.survival+term)
def curvature(a,b,d,c,y,pay):
    Q=a.n;w=a.w
    E,C,H=b[Q:2*Q],b[-2],b[-1]
    E1,C1,H1=d[Q:2*Q],d[-2],d[-1]
    E2,C2,H2=c[Q:2*Q],c[-2],c[-1]
    N,R=y[0],y[1:]
    v=E@pay;v1=E1@pay;v2=E2@pay
    den=1.+w.interference*N+(R@E)/H
    de=(R@(E1-E*(H1/H)))/H
    dde=R@(E2-2.*E1*(H1/H)+E*(2.*(H1/H)**2-H2/H))/H
    term=(1.-w.survival)*(v/(den*C))**w.selection
    f=term/(w.survival+term)
    z=v1/v-de/den-C1/C
    zz=v2/v-(v1/v)**2-dde/den+(de/den)**2-C2/C+(C1/C)**2
    return w.selection*f*(zz+(1.-f)*w.selection*z*z)
def second(a,law,vec,h=.0016):
    # One-sided derivatives of order two, with cancellation reduced by
    # subtracting the common value before applying the weights.
    mat=spread(a,law,h*np.arange(-5,6),vec)
    w=np.array([-154.,214.,-156.,61.,-10.])/(12.*h*h)
    return np.stack([w@(mat[:5][::-1]-mat[5]),w@(mat[6:]-mat[5])])
def perturb(y):
    return np.asarray(y,dtype=complex)[None,:]+1.e-20j*np.eye(len(y))
def eco_jac(a,y,tab,cap):
    return resident(a,perturb(y),tab,cap)[0].imag.T*1.e20
def fixed_eq(a,y,tab,cap):
    v,_,f=resident(a,y,tab,cap)
    diff=v-y
    diff[...,:len(tab)]=f-1.
    return diff
def point(a,tab,cap,guess,tol=3.e-10):
    def fun(s):return fixed_eq(a,s,tab,cap)
    def jac(s):return fun(perturb(s)).imag.T*1.e20
    q=root(fun,guess,jac=jac,options=dict(xtol=1.e-11,maxfev=180))
    err=np.max(abs(fun(q.x)))
    if err>tol or np.min(q.x)<=0 or not np.isfinite(err):return None
    return q.x
def locate(a,rho=.25,direction=X,steps=800,cache=None):
    tab=table(a)[None,:]
    d=basejet(a,rho,direction)
    if cache is None:
        cap,src,rare,n=collect_shapes(a.m)
        f,raw,N=GRID,*equilibrate(a,cap,rare,n,steps)
        y=np.column_stack([N,raw.reshape(len(N),a.n)])
    else:f,y=cache
    pay=resident(a,y,tab,cap_at(a,.6))[1] # pay pre-renewal, hence independent of current K
    grad=analytic_g(a,tab[0],d,y,pay)
    def mix(s,c):
        nxt,v,w=resident(a,s,tab,c);val=nxt-s
        val[...,0]=w[...,0]-1.
        return np.concatenate([val,analytic_g(a,tab[0],d,s,v)[...,None]],axis=-1)
    def fun(x):
        return mix(x[:-1],cap_at(a,expit(x[-1])))
    def jac(x):
        s=x[:-1]
        mat=mix(perturb(s),cap_at(a,expit(x[-1]))).imag.T*1.e20
        z=np.zeros(len(x));z[-1]=2.e-5
        return np.column_stack([mat,(fun(x+z)-fun(x-z))/4.e-5])
    marks=np.where((np.signbit(grad[:-1])!=np.signbit(grad[1:]))&(np.min(y[:-1],1)>0.)&(np.minimum(y[1:,0],y[:-1,0])>1.e-5))[0]
    roots=[]
    for j in marks:
        t=grad[j]/(grad[j]-grad[j+1])
        guess=np.r_[(1-t)*y[j]+t*y[j+1],logit((1-t)*f[j]+t*f[j+1])]
        try:
            q=root(fun,guess,jac=jac,options={'xtol':2.e-12,'maxfev':95})
            err=np.max(abs(fun(q.x)))
        except (ArithmeticError,ValueError,RuntimeError):continue
        r=expit(q.x[-1])
        if err<1.e-9 and np.min(q.x[:-1])>0 and .10<=r<=.95 and all(abs(r-v[0])>1.e-7 for v in roots):
            roots.append((r,q.x[:-1],err))
    roots.sort(key=lambda v:abs(v[0]-.73))
    return roots,len(marks),(f,y)
def spectrum(a,y,cap,rho=.25,direction=X,h=.0016):
    b=table(a);d=basejet(a,rho,direction)
    z=resident(a,y,b[None,:],cap)
    g=analytic_g(a,b,d,y,z[1])
    J=eco_jac(a,y,b[None,:],cap)
    F=resident(a,y,(b+1.e-20j*d)[None,:],cap)[0].imag*1.e20
    tangent=np.linalg.solve(np.eye(len(y))-J,F)
    t=y+1.e-20j*tangent
    pay=resident(a,t,(b+1.e-20j*d)[None,:],cap)[1]
    B=analytic_g(a,b,d,t,pay).imag*1.e20
    S,W,U,V=components_3(a,y[None,1:],y[:1])
    U,V=U@direction,V@direction
    W=W[0]
    P,Q=np.exp(-a.t),np.exp(a.t-a.s)
    G=S[0]+(1-rho)*(W@(1-P)*components_3vec(a,0)+W@(1-Q)*components_3vec(a,1))
    assert abs(G@direction-g)<1.e-10
    lo=Hidden(rho,rho,'low');hi=Hidden(rho,rho,'high')
    data=dict(density=y[0],err=abs(z[0]-y).max(),rate=abs(z[2][0]-1.),gradient=g,feedback=B,
        radius=max(abs(np.linalg.eigvals(J))),weight_min=W.min(),gx=G[0],gh=G[1],gz=G[2],norm=np.linalg.norm(tangent))
    changes={}
    for H in [lo,hi,Hidden(rho,rho)]:
        dd=second(a,H,direction,h)
        A=np.array([curvature(a,b,d,v,y,z[1]) for v in dd])
        delta=0.;left=0.;right=0.
        for slope,(T,l,r,t) in zip([U,V],H.values(a)):
            m=((1.-t)*l*l*(1.-l)+t*r*r*(1.-r))/(T*(1.-T)*(1.-rho))
            f=2.*slope**2*W*(1.-rho)*(1.-T)
            left+=f@(m-(T+rho*(1.-T)))
            right+=f@(m-(1.-rho)*T)
        changes[H.shape]=A,A+left,A+right
        data.update({H.shape+'_left':A[0],H.shape+'_right':A[1]})
    orig,l,r=changes['low']
    width=2.*rho*(1.-rho)*W@((1.-P)*U**2+(1.-Q)*V**2)
    err=max(np.max(abs(r-l-width)),*[max(np.max(abs(d0-l)),np.max(abs(d1-r))) for _,d0,d1 in changes.values()])
    if err>1.e-6:raise ArithmeticError(('third moment',err))
    data.update(width=width,lower_left=l[0],upper_left=r[0],lower_right=l[1],upper_right=r[1],range_err=err)
    # Paired-criterion clearance. Make A negative on both sides and
    # A+B negative, or choose a common offset to yield a local minimum
    # with convergence on both sides. The latter margin is maximized at
    # the intersection, subject to shift in [0,width].
    def stable(M):return -max(M)-max(0.,B)
    def branch(M):return min(min(M),-max(M)-B)
    low=changes['low'][0];high=changes['high'][0]
    k=np.clip((-B-max(l)-min(l))/2.,0.,width) if width>0 else 0.
    data.update(pair=min(stable(low),branch(high)),possible=min(stable(l),branch(l+k)),
        branch_high=branch(high),stable_low=stable(low),offset=k)
    return data
def components_3vec(a,index):
    return np.array([differential(a,vec)[index] for vec in np.eye(3)])
def check(a,rho=.25,vec=X,cache=None):
    rs,n,cache=locate(a,rho,vec,cache=cache)
    if len(rs)==0: return dict(roots=0,candidates=n,valid=0),None,cache
    f,y,e=rs[0];k=cap_at(a,f)
    out=spectrum(a,y,k,rho,vec)
    valid=out['radius']<1. and out['err']<1.e-9 and out['rate']<1.e-9 and out['weight_min']>=0.
    out.update(roots=len(rs),candidates=n,residual=e,f=f,valid=int(valid))
    return out,y,cache

def pair(a,H,y,cap,t,vec=X):
    tt=np.array([-t,t]);u=spread(a,H,tt,vec)
    zero=table(a)[None,:]
    s0=logfit(a,u,y,resident(a,y,zero,cap)[1])
    row=dict(step=t,law=H.shape,minus_focal=s0[0],plus_focal=s0[1],mono=0,coexist=0)
    p=[point(a,v[None,:],cap,y) for v in u]
    if any(v is None for v in p):return row
    z=np.stack([logfit(a,u,b,resident(a,b,v[None,:],cap)[1]) for b,v in zip(p,u)])
    row.update(mono=1,minus_invades=z[1,0],plus_invades=z[0,1],
        own_error=abs(np.diag(z)).max(),mutual=int(z[1,0]>0 and z[0,1]>0))
    k=point(a,u,cap,np.r_[y[0]/2,y[0]/2,y[1:]])
    if k is None:return row
    nxt,pay,fit=resident(a,k,u,cap)
    rho=max(abs(np.linalg.eigvals(eco_jac(a,k,u,cap))))
    # Probe nearby mutants and check that each resident is at replacement.
    def g(step):
        probe=spread(a,H,np.r_[tt+step,tt-step],vec)
        d=logfit(a,probe,k,pay,k=2)
        return (d[:2]-d[2:])/(2*step)
    g1=g(.00001);g2=g(.000005)
    mid=logfit(a,zero,k,pay,k=2)[0]
    row.update(coexist=1,coexist_ST=int(rho<1.),minus_count=k[0],plus_count=k[1],radius=rho,
              pair_err=abs(nxt-k).max(),pair_rate=abs(fit-1.).max(),minus_g=g2[0],plus_g=g2[1],
              g_error=abs(g1-g2).max(),outward=int(g2[0]<0.<g2[1]),mid=mid)
    return row
def independent(a,H,z,y,cap,rho=.25,vec=X,step=.0003):
    t=step;pos=np.arange(-4.,5.)*t
    tabs=spread(a,H,pos,vec)
    m=a.m;Q=a.n;w=a.w
    # Independent fixed-point iteration using the direct single-resident map.
    N=np.full(9,.6);R=np.tile(.78*cap[:,None]*m.src,(9,1,1))
    U=tabs[:,:Q];E=tabs[:,Q:2*Q];C,lim=tabs[:,2*Q:].T
    for j in range(3000):
        B=1.+w.interference*N+(R.reshape(9,Q)*E).sum(1)/lim
        h=N[:,None]*U/B[:,None]
        pay=R.reshape(9,Q)*(1.-np.exp(-h))/h
        rate=w.survival+(1.-w.survival)*((pay*E).sum(1)/(B*C))**w.selection
        left=(R.reshape(9,Q)*np.exp(-h)).reshape(9,m.G,m.n)
        R2=(1.-w.immigration)*(left*m.growth/(1.+m.k*left.sum(-1)/cap)[:,:,None])@m.T[3]+w.immigration*cap[:,None]*m.src
        if np.max(abs(R2-R))+np.max(abs(rate-1.))<2.e-15:break
        N=N*rate;R=R2
    # Rows are residents. Columns are possible mutants.
    D=1.+w.interference*N[:,None]+(R.reshape(9,Q)@E.T)/lim
    F=np.log(w.survival+(1.-w.survival)*((pay@E.T)/(D*C))**w.selection)
    L=F[4,:5][::-1];H1=F[4,4:]
    second=np.array([35.,-104.,114.,-56.,11.])/(12*t*t)
    e=max(abs(N[4]-y[0]),np.max(abs(R[4].ravel()-y[1:])))
    left=second@L;right=second@H1
    B=(F[5,5]-F[5,3]+F[3,3]-F[3,5])/(4.*t*t)
    diag=abs(np.diag(F)).max()
    g1=F[5,6]-F[5,4];g0=F[3,4]-F[3,2]
    C=np.array([z[H.shape+'_left'],z[H.shape+'_right']])
    return dict(shape=H.shape,step=t,iteration_error=e,updates=j+1,fit_error=diag,left=left,right=right,
       mixed=B,A_err=abs(C-[left,right]).max(),B_err=abs(B-z['feedback']),left_probe=g0/(2*t),right_probe=g1/(2*t))
def panel_check(a):
    from repeated import panel
    rows=[]
    low=Hidden(.25,.25,'low');high=Hidden(.25,.25,'high')
    for n in [1,2,3,4]:
        panels=[]
        for h in (low,high):
            (P,l,r,t),(Q,u,v,y)=h.values(a)
            p=np.stack([l,l,r,r])
            q=np.stack([u,v,u,v])
            mass=np.stack([(1.-t)*(1.-y),(1.-t)*y,t*(1.-y),t*y])
            counts,k=panel(n,p.ravel(),q.ravel())
            panels.append((k.reshape(len(counts),4,a.n)*mass).sum(1))
        for j in range(a.n):
            dist=.5*abs(panels[0][:,j]-panels[1][:,j]).sum()
            if n<=2:assert dist<2.e-13
            rows.append(dict(n=n,cell=j,P=P[j],Q=Q[j],counts=len(counts),tv=dist))
    return rows
def nominal():
    equilibrium=[];pairs=[];audit=[];panels=[]
    for mode,w in [('base',BASELINE),('smooth',replace(BASELINE,heat=0.,injury=0.))]:
        for typ in (['ends','partial','log','arithmetic'] if mode=='base' else ['ends']):
            a=spec(w,typ)
            if mode=='base':panels.extend([dict(style=typ,**row) for row in panel_check(a)])
            z,y,cache=check(a)
            assert y is not None
            cap=cap_at(a,z['f'])
            equilibrium.append(dict(mode=mode,style=typ,**z))
            meta=dict(mode=mode,style=typ,f=z['f'])
            for name in ['low','high']:
                h=Hidden(.25,.25,name)
                for step in [.0008,.0004,.0002]:
                    audit.append(dict(**meta,**independent(a,h,z,y,cap,step=step)))
                for step in [.01,.02,.03,.05,.075,.10,.15,.20,.25,.3,.4,.5,.6]:
                    pairs.append(dict(**meta,**pair(a,h,y,cap,step)))
            if typ=='ends' and mode=='base':
                np.savez_compressed(DEST/'anchor.npz',state=y,f=z['f'],capacity=cap)
    for k,p in [('points',equilibrium),('coexistence',pairs),('forward_check',audit),('trials',panels)]:
        pd.DataFrame(p).to_csv(DEST/(k+'.csv'),index=False)
    P=pd.DataFrame(pairs)
    print(pd.DataFrame(equilibrium)[['mode','style','f','gradient','gh','gz','low_left','low_right','high_left','high_right','feedback','pair','possible']].round(6).to_string(index=False))
    print(P.query("mode=='base' & style=='ends' & step in [.01,.05,.1,.2,.3]").round(8).to_string(index=False))
    print(pd.DataFrame(audit)[['iteration_error','A_err','B_err']].max())
def world(j):
    w=envelope(3,SEEDS[j//8])[j%8]
    r=[]
    for key in ('ends','partial','log','arithmetic'):
        a=spec(w,key)
        z,y,cache=check(a)
        r.append(dict(world=j,style=key,**z))
    return r
def sample():
    rows=[];n=int(os.getenv('APEX_JOBS',4))
    t0=perf_counter()
    with ProcessPoolExecutor(n) as pool:
        for j,part in enumerate(pool.map(world,range(64))):
            rows.extend(part)
            if j%8==7:print(j+1,round(perf_counter()-t0,2),flush=True)
    z=pd.DataFrame(rows)
    z.to_csv(DEST/'transfer.csv',index=False)
    for j in ('pair','possible'):
        for c in [0.,.005]:z[j+'_'+str(c)]=(z.valid.eq(1)&z[j].gt(c)).astype(int)
    z['no_root']=z.roots.eq(0).astype(int);z['multiple']=z.roots.gt(1).astype(int)
    y=z.groupby('style')[['valid','no_root','multiple','pair_0.0','pair_0.005','possible_0.0','possible_0.005']].sum()
    y.to_csv(DEST/'summary.csv')
    print(y.to_string())
if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    nominal()
    if 'fast' not in sys.argv:sample()
