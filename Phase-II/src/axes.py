"""Local gradients for all three axes, with analytical directional derivatives.
Rank limitation and externally motivated sensitivity axes, not fossil G estimates.
"""
from exact_body import moments
from mechanics import BASE,M0,I0,H0,seg,base_swing,C0
from identified import *
from covariance import proxies
from links import factors,elastic,FAMILIES
def differential(a,y):
    w=a.w
    x,h,z=map(float,y)
    d=z+w.distal*x
    dm=(2*BASE[:2].sum()+BASE[2])*h
    vp=-dm*w.balance/BASE[3:].sum()
    vb=vp-dm*(1.-w.balance)/BASE[3]
    l=np.exp(w.tail);dn=l**(-.5)
    v=np.column_stack([np.ones(6),[1,1,1,l,1,1],[1,1,1,dn,1,1],np.ones(6)])
    dv=np.column_stack([np.zeros(6),[0,0,0,0,0,d],.5*np.array([2*h,h,vb,dn*vp,vp,vp-d]),np.full(6,d)])
    mass=np.array([2*h,h,vb,vp,vp,vp])
    M=moments();i,j=np.triu_indices(4)
    def sumQ(X):
        raw=(v[:,i]*v[:,j]*X)
        adj=(dv[:,i]*v[:,j]+dv[:,j]*v[:,i])*X
        return raw.sum(),adj.sum()+(mass[:,None]*raw).sum()
    u=(v*M[:,:4]).sum();r=(v*M[:,4:8]).sum()
    du=((v*mass[:,None]+dv)*M[:,:4]).sum()
    dr=((v*mass[:,None]+dv)*M[:,4:8]).sum()
    yaw,dyaw=sumQ(M[:,8:18]);swing,dswing=sumQ(M[:,18:28])
    yaw-=(u*u+r*r)/M0;dyaw-=2.*(du*u+dr*r)/M0
    hip=-(seg('Right','MTP')-seg('Right','Knee'))[2]/H0*d
    turn=vp-2*x/3.-dyaw/yaw
    acc=vp-x/3.-hip
    leg_swing=dswing/swing-2*hip
    support=u/(C0[0]*M0);pitch=du/(C0[0]*M0)+support*(x/3.-vp)
    # Relative swing and bending have value one at the reference.
    assert abs(swing/base_swing()-1.)<1.e-12
    U=w.turnslope*(.7*w.turn_gain*turn+.3*acc)
    V=w.biteslope*((w.inc*w.exp_bite+1.-w.inc)*x+2.*w.inc*w.head_eff*h)
    encounter=w.search*x+.35*hip
    metabolic=(1.-w.travel)*w.basal*x+w.travel*(x-.77*(hip+x/3.)+.15*leg_swing)
    support_term=w.support_cost*2.*support*pitch/(1.+w.support_cost*(support**2-1.))
    load=metabolic+support_term
    cap=.9*x
    rel=(a.masses/w.carry)**(3*w.shape)
    recovery=np.repeat(rel/(1.+rel),a.m.n)*x
    return U,V,encounter,load,cap,recovery
def components_3(a,stocks,n):
    derivatives=[differential(a,v) for v in np.eye(3)]
    fn,W,cond,raw=group_grad(a,stocks,n)
    assert W.min()>=-1.e-12
    stock=stocks.reshape(len(n),-1)
    T=stock@a.edible;B=1.+a.w.interference*n+T/a.cap0
    term=(1.-a.w.survival)*raw**a.w.selection
    rate=a.w.selection*term/(a.w.survival+term)
    U,V,K,L,H,E=[np.array(v) for v in zip(*derivatives)]
    C=W@(K[:,None]+E).T+rate[:,None]*((T/(a.cap0*B))[:,None]*H-L)
    # Valid even when the split has changed. Cross-check one direction.
    np.testing.assert_allclose(fn(a.t),C[:,0]+W@factors(a,a.t,FAMILIES[0]),atol=1.e-12,rtol=0.)
    return C,W,U,V
def response_set(a,stocks,n):
    C,W,U,V=components_3(a,stocks,n)
    def calc(ts,link=('logistic','logistic')):
        t=np.array(ts).reshape(-1,a.n)
        return C[None,:,:]+(elastic(t,link[0])@W.T)[:,:,None]*U+(elastic(a.s-t,link[1])@W.T)[:,:,None]*V
    return calc,C,W,U,V
def iso(U,V):
    r=np.cross(U,V)
    if np.linalg.norm(r)<1.e-12 or abs(r[0])<1.e-12:raise ValueError('degenerate')
    return r/r[0]
def directions(w):
    names=[];rows=[]
    for key,G in proxies(w.distal).items():
        for i,trait in enumerate(('mass','head','leg')):
            names.append((key,trait));rows.append(G[:,i]/G[i,i])
    return names,np.array(rows)
def bounds_3(a,b,stock,n):
    # Shape [directions, contexts]. For a direction with equal-sign
    # component slopes, return an outer bound and witnesses independently.
    calc,C,W,U,V=response_set(a,stock,n)
    names,R=directions(a.w)
    A=R@U;B=R@V
    pair=np.stack([R@x.T for x in calc([b.lower,b.upper])])
    lo=pair.min(0);hi=pair.max(0)
    # The interval [lo,hi] is always attained. Use analytic cellwise extrema
    # for any nonmonotone projections. These may not be jointly feasible.
    outer_lo=lo.copy();outer_hi=hi.copy()
    k=(A*B>1.e-13)
    if k.any():
        u=A[k,None];v=B[k,None]
        crit=np.clip((a.s+np.log(u/v))*.5,b.lower,b.upper)
        def var(t):return -np.expm1(-t)*u-np.expm1(t-a.s)*v
        z=np.stack([var(t) for t in (b.lower,b.upper,crit)])
        outer_lo[k]=R[k]@C.T+z.min(0)@W.T
        outer_hi[k]=R[k]@C.T+z.max(0)@W.T
    if np.min(lo-outer_lo)<-1.e-10 or np.min(outer_hi-hi)<-1.e-10:raise ArithmeticError('order')
    return names,R,lo,hi,outer_lo,outer_hi,k
def audit_axis(a,stock,n):
    calc,C,W,U,V=response_set(a,stock,n)
    v=iso(U,V)
    b=a.bounds('ordered')
    splits=np.array([b.lower,b.upper,a.t,.17*b.lower+.83*b.upper])
    r=np.stack([calc(splits,p) for p in FAMILIES])
    err=float(np.max(np.abs(r@v-C@v)))
    # one finite-difference direction per basis vector, plus the invariant
    # and a non-orthogonal, arbitrary combination, using full body evaluations.
    tests=np.vstack([np.eye(3),v,np.array([.35,-.53,.61])])
    h=1.e-6
    ys=(h*np.stack([-tests,tests])).reshape(-1,3)
    fd=0.
    for i,t in enumerate(splits):
        y=np.log(a.weight(ys,t,stock[0].ravel(),n[0])).reshape(2,-1)
        delta=(y[1]-y[0])/(2*h)
        fd=max(fd,np.abs(delta-tests@r[0,i,0]).max())
    check=mass_tangent(a);analytic=differential(a,[1,0,0])
    raw=max(np.abs(np.asarray(x)-y).max() for x,y in zip(check,analytic))
    return dict(null_error=err,derivative_error=fd,x_error=raw,u0=U[0],u1=U[1],u2=U[2],v0=V[0],v1=V[1],v2=V[2],h=v[1],z=v[2])
def verify():
    for w in [BASELINE]+envelope(3,5313741):
        a=Factorization(basis(w,designs()['log']))
        _,s,_,n=collect_shapes(a.m)
        e=audit_axis(a,s,n)
        print(np.round(list(e.values())[:3],12))
        assert e['derivative_error']<3.e-5 and e['null_error']<1.e-9 and e['x_error']<1.e-11
        b=a.bounds('local');data=bounds_3(a,b,s,n)
if __name__=='__main__':verify()