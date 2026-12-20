"""AK. An exact mass path does not identify a two-input response to shape.
Analytic body map plus explicit marginal mixtures and zero-marginal couplings.
The numerical audits are secondary to protocol/43_dependence.md.
"""
from dataclasses import dataclass,asdict
from collections import defaultdict
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.optimize import brentq
from io_apex import *
from axes import components_3,differential
from exact_body import moments,seg,H0,M0
from probe_trial import Factorization,basis,designs,BASELINE,worlds,GRID
from hidden import collect_shapes
DEST=OUT/'dependence'
POWERS=np.array([-1.,-.5,0.,.5,1.,2.])
def yaw_coeff(w):
    e=np.array([[0.,0.,0.,1.]]*6)
    e[5]=[0.,1.,-.5,1.]
    M=moments()
    l=np.exp(w.tail)
    v=np.column_stack([np.ones(6),[1,1,1,l,1,1],[1,1,1,l**(-.5),1,1],np.ones(6)])
    i,j=np.triu_indices(4)
    J=defaultdict(float)
    for k,a in zip((e[:,i]+e[:,j]).ravel(),(M[:,8:18]*v[:,i]*v[:,j]).ravel()):J[k]+=a
    for m in (M[:,:4],M[:,4:8]):
        for k,a in zip(e.ravel(),(m*v).ravel()):
            for r,b in zip(e.ravel(),(m*v).ravel()):J[k+r]-=a*b/M0
    assert set(J)==set(POWERS)
    return np.array([J[i] for i in POWERS])
class PathLaw:
    def __init__(self,w):
        self.w=w
        self.c=c=yaw_coeff(w)
        assert np.all(np.sign(c)==[1,1,1,-1,1,1])
        self.k=-(seg('Right','MTP')-seg('Right','Knee'))[2]/H0
        assert 0.<self.k<1.
        self.t,self.g=w.turnslope,w.turn_gain
        self.b=w.biteslope*(w.inc*w.exp_bite+1-w.inc)
        self.e=w.distal/self.b
        e=abs(self.e)
        r=abs(c[3])/(2*np.sqrt(c[2]*c[4]))
        K=(2.+.5*r)/(np.cos(2*np.pi*e)-r)
        assert e<.25 and K>0.
        m=self.t*(.7*self.g*2./3.+.1)/self.b
        y=self.t*(.7*self.g*K+.3)*e
        self.lam=min(1.,.98/(m+y))
        self.s=m+self.t*(.7*self.g*(c@POWERS)/c.sum()+.3*self.k)*self.e
        self.meta=dict(r=r,K=K,m=m,max_log_error=y,min_s=m-y,max_s=m+y,lam=self.lam,s=self.s,e=e,
                       k=self.k,b=self.b,**{'c'+str(i):v for i,v in enumerate(c)})
        assert m-y>0 and m-y-1.e-14<=self.s<=m+y+1.e-14 and self.lam*(m+y)<.981
    def F(self,v):
        v=np.asarray(v)
        J=np.exp((self.e*v[...,None])*POWERS)@self.c
        H=1.-self.k+self.k*np.exp(self.e*v)
        return -self.t*(.7*self.g*(2*v/(3*self.b)+np.log(J/self.c.sum()))+.3*(v/(3*self.b)+np.log(H)))
    def psi(self,v):return -self.lam*self.F(v)
    def audit(self,a):
        x=np.linspace(-2.75,1.25,257)
        X=np.column_stack([x,np.zeros((len(x),2))])
        u,v,_=a.mv(X)
        err=max(np.max(abs(self.F(v)-u)),np.max(abs(self.b*x-v)))
        ux,vx=differential(a,[1,0,0])[:2]
        assert err<2.e-12 and abs(self.s+ux/vx)<1.e-11
        y=np.linspace(.0001,np.pi,13)
        z=np.linspace(-300.,300.,603)[:,None]+1j*y
        ratio=-self.F(z).imag/y
        assert self.meta['min_s']-1.e-12<=ratio.min() and ratio.max()<=self.meta['max_s']+1.e-12
        return dict(**self.meta,path=err,trial_min=ratio.min(),trial_max=ratio.max(),s_error=abs(self.s+ux/vx),
             generic_bound=1/(6.*(1.+self.s)),cycle=self.lam/12.,fraction_bound=self.lam*(1.+self.s)/2)
def integrate(a,P,stage,n=32768):
    """Integrate original conditional logits over the positive cut density."""
    test=np.array([-12.,-5.,-3.,-.8,-.05,0.,.4,2.,7.,12.])
    def curve(x):return a.psi(x) if stage=='q' else a.lam*x
    if stage=='p' and a.lam==1.:
        return dict(point=1,density_min=0.,mass=1.,mean=P,err=0.,slope_err=0.)
    t=np.linspace(-225.,225.,n,endpoint=False)+225./n
    y=curve(t+1j*np.pi)+logit(P)
    density=(np.exp(-abs(y.real))*np.sin(y.imag)/
            (1.+2.*np.exp(-abs(y.real))*np.cos(y.imag)+np.exp(-2.*abs(y.real))))/np.pi
    # No normalization or sign clipping. No analytic rates used on this side.
    wt=density*(450./n)
    direct=expit(test[:,None]-t)@wt
    deriv=expit(-t)@wt-(expit(-t)**2)@wt
    control=P*(1-P)*a.lam*(a.s if stage=='q' else 1.)
    err=max(abs(direct-expit(logit(P)+curve(test))))
    return dict(point=0,density_min=density.min(),mass=wt.sum(),mean=expit(-t)@wt,
               err=err,slope_err=abs(deriv-control))
def skeleton(path,observed,edge=3.0):
    # Choose the coordinate farther from 0 in log distance on each extra body.
    log_roots=[]
    for U,V in observed:
        value=max((U,path.F(V)),key=abs)*path.lam
        if abs(value)<1.e-14:raise ValueError('duplicate base measurement')
        log_roots.append(value)
    roots=np.exp(np.unique(log_roots))
    d=np.exp(np.linspace(-edge,edge,len(roots)+3))
    c=np.array([np.prod(-t-roots)/np.prod(d[d!=t]-t) for t in d])
    b=-d*c
    K=c[:,None]*b-b[:,None]*c
    scale=abs(K).max()
    K/=scale
    H=(np.prod(1.-roots)/np.prod(1.+d))**2*path.lam/scale
    A=1./(1.+d)
    np.testing.assert_allclose(K.sum(1),0.,atol=5.e-13)
    np.testing.assert_allclose((path.lam*A*(1-A))@K@(1-A),H,atol=2.e-13)
    return A,K,H
def weights(P,A,alpha):
    # Allocate equal, positive mass t to each special class and retain an
    # ordinary homogeneous rate on the rest. All rates lie strictly inside (0,1).
    assert np.isclose(np.mean(A),.5)
    k=2*np.minimum(P,1-P)*alpha
    assert np.min(k)>0. and np.max(k)<1.
    weight=k/len(A);rest=(P-.5*k)/(1.-k)
    assert np.min(rest)>0. and np.max(rest)<1.
    return weight,1.-k,rest
class Pair:
    def __init__(self,a,path,extra=(),alpha=.75,edge=3.,fraction=.95):
        self.a,self.path,self.alpha=a,path,alpha
        self.A,self.K,self.H=skeleton(path,extra,edge)
        self.P,self.Q=np.exp(-a.t),np.exp(a.t-a.s)
        self.x=weights(self.P,self.A,alpha);self.y=weights(self.Q,self.A,alpha)
        self.rho=self.x[0]*self.y[0]*fraction
        self.gamma=fraction
    def mixtures(self,U,V):
        t=np.asarray(U).reshape(-1,1);v=np.asarray(V).reshape(-1,1)
        A=self.A;k=self.path
        m=expit(logit(A)+k.lam*t)
        n=expit(logit(1.-A)+k.psi(v))
        def full(c,s,r):
            w,u,p=r
            g=expit(logit(p)+s)
            return c.sum(1)[:,None]*w+g*u
        return m,n,full(m,t,self.x),full(n,v,self.y)
    def joint(self,U,V):
        m,n,p,q=self.mixtures(U,V)
        return p,q,p*q,((m@self.K)*n).sum(1)[:,None]*self.rho
    def partial(self):
        P,Q=self.P,self.Q
        S=(self.A*(1.-self.A)).sum()
        def slope(w,k):
            t,u,y=w
            return k*S*t+u*y*(1.-y)
        k=self.path
        p=slope(self.x,k.lam)
        q=slope(self.y,k.lam*k.s)
        # Return the centre derivatives and the offset to one extremity.
        return p*Q,P*q,self.H*self.rho,k.s*self.H*self.rho
    def gradient(self,C,W,U,V):
        S=(self.P*self.Q)
        x,y,e,g=self.partial()
        center=C+(W@(x/S))[:,None]*U+(W@(y/S))[:,None]*V
        half=(W@(e/S))[:,None]*U+(W@(g/S))[:,None]*V
        assert np.max(abs(half[:,0]))<1.e-12
        return center,half
    def audit(self,extra):
        k=self.path
        V=np.linspace(-2.75,1.25,195)*k.b
        U=k.F(V)
        if extra:
            u,v=np.asarray(extra).T
            U=np.r_[U,u];V=np.r_[V,v]
        p,q,z,g=self.joint(U,V)
        u=np.r_[U[:4],-.8,-.02,.03,.1,.75,1.6]
        v=np.r_[V[:4],-.4,.67,.18,1.15,.25,3.]
        m,n,P,Q=self.mixtures(u,v)
        _,_,Z,H=self.joint(u,v)
        a,b,c,d=self.partial()
        # Direct discrete joint laws with full marginals per cell.
        err=0.;low=1.
        for sign in (-1.,1.):
            def add(w,M,t):
                f,h,r=w
                wt=np.column_stack([np.tile(f[:,None],(1,len(self.A))),h])
                mat=np.concatenate([np.tile(M[:,None,:],(1,len(f),1)),
                    expit(logit(r)+t[:,None])[:,:,None]],axis=-1)
                return wt,mat
            x,g1=add(self.x,m,u)
            y,g2=add(self.y,n,v)
            G=x[:,:,None]*y[:,None,:]
            G[:,:-1,:-1]+=sign*self.rho[:,None,None]*self.K
            low=min(low,float(np.min(G)))
            err=max(err,np.max(abs(G.sum(-1)-x)),np.max(abs(G.sum(-2)-y)))
            r=np.einsum('nti,tij,ntj->nt',g1,G,g2)
            err=max(err,np.max(abs(r-Z-sign*H)))
        step=1.e-5
        _,_,z1,t1=self.joint(np.array([-1,1,0,0])*step,np.array([0,0,-1,1])*step)
        fd=max(abs((z1[1]-z1[0])/(2.*step)-a).max(),abs((z1[3]-z1[2])/(2.*step)-b).max(),
               abs((t1[1]-t1[0])/(2.*step)-c).max(),abs((t1[3]-t1[2])/(2.*step)-d).max())
        assert low>0 and abs(g).max()<1.e-12 and err<1.e-12 and fd<2.e-9
        return dict(known_bodies=len(U),extra=len(extra),special=len(self.A),coefficient=self.H,minimum_joint=low,
             full_error=err,match=2.*abs(g).max(),fd=fd,max_probe_gap=2.*abs(H).max(),max_partial=2.*max(c))

def full_weight(pair,Y,stock,N,sign):
    a=pair.a;w=a.w
    raw=a.evaluate(Y,a.t)
    U,V,A=a.mv(Y)
    _,_,Z,H=pair.joint(U,V)
    E=raw[:,a.n:2*a.n]*(A[:,None]*(Z+sign*H)/raw[:,:a.n])
    _,_,pay,_=a._parts(stock,N)
    den=1.+w.interference*N+(E@stock)/raw[:,2*a.n+1]
    return np.log(w.survival+(1.-w.survival)*((E@pay)/(den*raw[:,2*a.n]))**w.selection)
def threshold(a,pair,axis=1):
    def gradient(f,sign):
        w,n=a.inputs(f)
        args=components_3(a,np.array([w]),np.array([n]))
        c,h=pair.gradient(*args)
        return (c+sign*h)[0,axis]
    for sign in [-1,0,1]:
        f=brentq(gradient,.1,.95,args=(sign,),xtol=2.e-14) if gradient(.1,sign)*gradient(.95,sign)<=0 else np.nan
        yield dict(sign=sign,f=f,**{f'g{j}':gradient(f,j) for j in [-1,0,1] if np.isfinite(f)})
def run():
    DEST.mkdir(exist_ok=True)
    cert=[];dens=[];check=[];cloud=[];target=[];surfaces=[]
    for i,w in [(-1,BASELINE),*worlds()]:
        a=Factorization(basis(w,designs()['log']))
        path=PathLaw(w);cert.append(dict(world=i,**path.audit(a)))
        _,S,_,N=collect_shapes(a.m)
        C,W,U,V=components_3(a,S,N)
        if i in [-1,0,1,14,23,46,63]:
            for stage in ['p','q']:
                for P in [.01,.1,.35,.5,.68,.92,.995]:
                    out=integrate(path,P,stage)
                    if out['err']>1.e-9 or abs(out['mass']-1.)>1.e-9:out=integrate(path,P,stage,262144)
                    dens.append(dict(world=i,stage=stage,P=P,**out))
        probes=[(.05,.10,-.04),(.3,.02,.08),(.0,.0,.1),(.25,-.25,.02),(.35,.05,.02),(-.5,.1,-.1)]
        u,v,_=a.mv(np.asarray(probes))
        for extras in [0,1,3,6] if i<8 else [0]:
            extra=list(zip(u,v))[:extras]
            P=Pair(a,path,extra)
            o=P.audit(extra)
            center,half=P.gradient(C,W,U,V)
            result=dict(world=i,**o,head=2.*abs(half[:,1]).max(),leg=2.*abs(half[:,2]).max())
            if i<8:
                s,n=a.inputs(.80)
                j=np.argmin(abs(GRID-.8))
                h=8.e-7
                Y=np.r_[-np.eye(3)*h,np.eye(3)*h]
                err=0.
                for sign in [-1.,0.,1.]:
                    f=full_weight(P,Y,s,n,sign)
                    err=max(err,abs((f[3:]-f[:3])/(2*h)-(center+sign*half)[j]).max())
                assert err<2.e-6
                result.update(chain_fd=err)
            check.append(result)
            if extras==0:
                if i==-1:
                    x=np.linspace(-2.75,1.25,321)
                    for shape,h,z in [('axis',0.,0.),('breadth',.1,0.),('less',-.1,0.),('leg',0.,.12)]:
                        coords=np.column_stack([x,0.*x+h,0.*x+z])
                        Ux,Vx,_=a.mv(coords)
                        p,q,r,d=P.joint(Ux,Vx)
                        for idx in [10,30,51,71,86]:
                            surfaces.append(pd.DataFrame(dict(x=x,shape=shape,h=h,z=z,cell=idx,U=Ux,V=Vx,
                                 reach=p[:,idx],control=q[:,idx],center=r[:,idx],minus=r[:,idx]-d[:,idx],plus=r[:,idx]+d[:,idx])))
                for alpha in (.15,.45,.75,.95):
                    obj=Pair(a,path,alpha=alpha)
                    center,half=obj.gradient(C,W,U,V)
                    if i<0:
                        for row in threshold(a,obj):target.append(dict(alpha=alpha,**row))
                    fields={}
                    for j,name in enumerate(['x','h','z']):
                        fields[name]=center[:,j]
                        fields[name+'_gap']=2.*half[:,j]
                        fields[name+'_straddle']=(abs(center[:,j])<abs(half[:,j])).astype(int)
                    cloud.append(pd.DataFrame(dict(world=i,f=GRID,alpha=alpha,**fields)))
    out=pd.DataFrame(cert);den=pd.DataFrame(dens);audit=pd.DataFrame(check);stats=pd.concat(cloud,ignore_index=True)
    out.to_csv(DEST/'certificate.csv',index=False);den.to_csv(DEST/'integral.csv',index=False);audit.to_csv(DEST/'audit.csv',index=False)
    pd.DataFrame(target).to_csv(DEST/'centering.csv',index=False)
    for name,z in [('gradient',stats),('curves',pd.concat(surfaces))]:
        z.to_csv(DEST/(name+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    raw=stats[stats.world>=0]
    k=raw.groupby('alpha').agg(cells=('world','size'),head_max=('h_gap',lambda x:abs(x).max()),head_mid=('h_gap',lambda x:abs(x).median()),
              head_changes=('h_straddle','sum'),leg_max=('z_gap',lambda x:abs(x).max()),leg_changes=('z_straddle','sum'))
    k.to_csv(DEST/'transfer.csv')
    print(out.loc[0].to_string());print(out[['max_s','min_s','lam','s','fraction_bound','path']].agg(['min','max']))
    print(den.agg({'mass':['min','max'],'err':['min','max'],'slope_err':['min','max'],'density_min':['min','max']}))
    print(audit.groupby('extra')[['match','full_error','fd','max_probe_gap','max_partial','head','leg','chain_fd']].max().to_string())
    print(k.to_string());print(pd.DataFrame(target).to_string())
    assert den.err.max()<2.e-9 and abs(den.mass-1.).max()<2.e-9 and den.density_min.min()>=0
    assert den.slope_err.max()<2.e-9
if __name__=='__main__':run()
