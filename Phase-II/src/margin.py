"""Mechanistic diagnostic for test I. The analytical crossing is for a monomorph.
The empirical target is an absorbing event in the full simulation.
"""
from individual import *
from design import designs
from deep_time import trial_list,D as TRANSFER
from tempo import collect
from turnover import schedule
from scipy.optimize import brentq
from scipy.stats import rankdata
from scipy.special import logit,expit
from functools import lru_cache
import pandas as pd,sys,time
R=OUT/'margin'
SCORES=['minus_log_Z','census','small_mean','low_mass','small_N40']
@lru_cache(maxsize=6)
def basis(w,food):
    return Population(w,Box(3,3,3,8,-.3,.3,.06,.06),food)
def fixed(m):
    w=m.w
    if w.immigration<=0:raise ValueError('requires positive supply inflow')
    out=[];rho=[];roots=[]
    for j in range(m.G):
        A=(1.-w.immigration)*m.T[3].T*m.growth[j]
        src=w.immigration*m.src
        radius=np.max(abs(np.linalg.eigvals(A)))
        def p(alpha):return np.linalg.solve(np.eye(m.n)-A/alpha,src)
        def h(r):return 1.+m.k[j]*p(r).sum()-r
        lo=max(1.,float(radius)+1.e-10)
        hi=max(lo*2.,1.+m.k[j]*np.exp(m.rate[j])*4.)
        while h(hi)>0:hi*=2.
        r=brentq(h,lo,hi,xtol=1.e-15,rtol=1.e-15)
        v=p(r)
        assert v.min()>0. and abs(1+m.k[j]*v.sum()-r)<1.e-8
        out.append(v);rho.append(radius);roots.append(r)
    z=np.stack(out)
    check=(1.-w.immigration)*(z*m.growth/(1.+m.k*z.sum(axis=1))[:,None])@m.T[3]+w.immigration*m.src
    error=np.max(abs(check-z))
    assert error<1.e-8
    return z,np.array(rho),np.array(roots),error
def settle(m,z=None,tol=2.e-13):
    w=m.w
    if z is None:z=np.tile(m.src,(m.G,1))
    for j in range(50000):
        a=(1-w.immigration)*(z*m.growth/(1.+m.k*z.sum(axis=1))[:,None])@m.T[3]+w.immigration*m.src
        if np.max(abs(z-a))<tol:return a,j+1
        z=a
    raise ValueError('time iteration did not settle')
def limits(m,coeff,shapes,capacity):
    Q=m.n*m.G
    hit,credit=coeff[:,:Q],coeff[:,Q:2*Q]
    load,cap=coeff[:,2*Q],coeff[:,2*Q+1]
    u=np.einsum('ngd,gd->ng',credit.reshape(-1,m.G,m.n),shapes)
    raw=u@capacity
    Z=raw/(1.+raw/cap)/load
    cross=np.full(len(Z),np.nan)
    if m.G==2:
        ok=(cap>load)&(u[:,1]!=u[:,0])
        cross[ok]=(cap[ok]*load[ok]/(cap[ok]-load[ok])/capacity.sum()-u[ok,0])/(u[ok,1]-u[ok,0])
    return Z,cross,u
def monomorphic(m,coeff,shape,capacity,initial,steps=40):
    w=m.w;n=m.n;Q=n*m.G
    x=initial.copy().astype(float)
    b=capacity[:,None]*shape
    stock=np.tile(b.ravel(),(len(x),1))
    raw=coeff[:,Q:2*Q];strike=coeff[:,:Q]
    cost,cap=coeff[:,2*Q],coeff[:,2*Q+1]
    for tick in range(steps):
        den=1.+w.interference*x+np.sum(raw*stock,axis=1)/cap
        hz=strike*(x/den)[:,None]
        removed=stock*np.exp(-hz)
        rate=np.sum(raw*stock*safe_ratio(hz),axis=1)/(den*cost)
        x*=w.survival+(1.-w.survival)*rate**w.selection
        left=removed.reshape(-1,m.G,n)
        replenish=(left*m.growth)/(1.+m.k[None,:]*left.sum(axis=2)/capacity)[:,:,None]
        y=(1.-w.immigration)*(replenish@m.T[3])+w.immigration*capacity[None,:,None]*m.src[None,None,:]
        stock=y.reshape(-1,Q)
    return x,stock
def predicted(i,c,data):
    m=basis(c.w,designs()[c.style])
    p,rho,roots,err=fixed(m)
    independent,steps=settle(m)
    direct=abs(independent-p).max()
    np.testing.assert_allclose(p,independent,atol=2.e-9,rtol=1.e-8)
    capacity=m.K(logit(c.f)-logit(c.w.heavy)+c.amp)
    d=data[data.late_N_half>0]
    # Populations with no animals at the switch are excluded from the risk assay.
    k=d.index.to_numpy()
    x=d[['late_'+v+'_half' for v in ('x','h','z')]].to_numpy()
    number=d.late_N_half.to_numpy()
    if len(k):
        ctab=reference_values(c.w,m.food,x,m.d)
        z,cross,u=limits(m,ctab,p,capacity)
        x40,_=monomorphic(m,ctab,p,capacity,number/c.scale)
        alpha=u[:,-1]-u[:,0]
        f=expit(logit(c.f)+c.amp)
        mask=np.isfinite(cross)
        assert np.all((((f-cross)*alpha)[mask]>=0.)==(z[mask]>=1.)) if m.G==2 else True
    else:z=cross=x40=alpha=np.empty(0)
    v=pd.DataFrame(dict(case=i,rep=k,lost=d.late_loss.to_numpy()>=0,N=number,x=x[:,0],h=x[:,1],z=x[:,2],
        Z=z,critical_f=cross,endpoint_difference=alpha,below=z<1.,minus_log_Z=-np.log(z),census=number,small_mean=-x[:,0],
        low_mass=-number*d.late_relative_kg_half.to_numpy(),small_N40=-c.scale*x40))
    check=dict(case=i,simulations=len(data),nonempty=len(k),equilibrium_residual=err,iteration_difference=direct,iteration_steps=steps,classes=m.G)
    return v,check
def area(s,y):
    u=rankdata(s)
    n=y.sum()
    return (np.sum(u[y])-n*(n+1)/2.)/(n*(len(y)-n)) if n and n<len(y) else np.nan
def scores(d):
    used=d.lost.astype(bool).to_numpy()
    test=d.below.astype(bool).to_numpy()
    a=dict(n=len(d),lost=int(used.sum()),survived=int((~used).sum()),outside_loss=int((used&~test).sum()),inside_survival=int((~used&test).sum()),
        sensitivity=test[used].mean() if used.any() else np.nan,specificity=(~test)[~used].mean() if (~used).any() else np.nan)
    return {**a,**{k:area(d[k].to_numpy(),used) for k in SCORES}}
def assess():
    R.mkdir(exist_ok=True,parents=True)
    out=[];units=[];aud=[]
    for i,(g,b,j,tag,c,n,ch) in enumerate(trial_list()):
        if g=='structural':continue
        d=collect(TRANSFER,i,n,ch)
        record=dict(group=g,block=b,world=j,spectrum=c.style,duration=c.duration)
        v,t=predicted(i,c,d)
        out.append(v.assign(**record));aud.append(dict(**t,**record));units.append(dict(**record,**scores(v)))
    obs=pd.concat(out,ignore_index=True)
    u=pd.DataFrame(units)
    obs.to_csv(R/'scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    u.to_csv(R/'by_case.csv',index=False)
    pd.DataFrame(aud).to_csv(R/'checks.csv',index=False)
    d=obs[obs.group=='envelope']
    panels=[]
    for style,a in d.groupby('spectrum'):
        panels.append(dict(spectrum=style,left_out=-1,**scores(a)))
        for b in range(8):
            panels.append(dict(spectrum=style,left_out=b,**scores(a[a.block!=b])))
    pooled=pd.DataFrame(panels)
    pooled.to_csv(R/'pooled.csv',index=False)
    t=pooled.query("spectrum=='ends' and left_out==-1").iloc[0]
    keep=u.query("group=='envelope' and spectrum=='ends' and lost>=5 and survived>=5")
    med=keep.minus_log_Z.median()
    r=dict(M1=bool(t.minus_log_Z>.75 and t.minus_log_Z-t.census>.05),
        M2=bool(len(keep)>=15 and med>.65),M3=bool(t.sensitivity>.70 and t.specificity>.70),
        pooled=t.minus_log_Z,n_informative=len(keep),median=float(med) if len(keep) else None)
    put(R/'decisions.json',r)
    print(r);print(pooled[pooled.left_out==-1].round(4).to_string(index=False))
if __name__=='__main__':assess()