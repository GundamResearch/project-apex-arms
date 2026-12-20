"""AJ. Sharp boxes in marginal logits, under the exact reference assumption."""
import numpy as np,pandas as pd
from io_apex import *
from itertools import product
from scipy.optimize import brentq
from scipy.special import expit
from probes import r,nodes,interval,law,width,curve,probe_body,OBSERVATIONS
from probe_trial import worlds,BASELINE,components,GRID,Factorization,basis,designs
from mechanics import M0,F0,metrics
DEST=OUT/'precision'
EPS=[0.,.0001,.001,.002,.005,.01,.02,.05,.1,.2]
TESTS={'one':(.20,),'half':(.50,),'fifth':(.8,),'close':(.95,),'two':(.2,.5),'three':(.2,.5,.8),
    'extra':(.2,.5,.8,.95),'either':(.95,1.05),'wide':(.8,1.25),'wide2':(.5,2.),'tripod':(.8,.95,1.25)}
def one(d,eps,power=1):
    x=abs(r(d))
    t=np.tanh(np.asarray(eps)*.5)
    with np.errstate(divide='ignore',invalid='ignore'):b=np.where(x>0.,np.minimum(1.,t/x),1.)
    return (x**power+b)/(1.+x**power*b)
def optimum(eps,pair=False):
    if not eps:return 0.,0.
    t=np.tanh(eps*.5)
    x=brentq(lambda r:2*r**3+t*r**4-t-2*t*t*r,t,1.,xtol=1.e-14) if pair else np.sqrt(t)
    d=4.*np.arctanh(x)
    q=float(one(d,eps,2 if pair else 1))
    if not pair:np.testing.assert_allclose(q,np.sqrt(-np.expm1(-2*eps)),atol=5.e-15)
    return d,q
def extremizer(x,y,query,tol=2.e-11):
    """Recover the *same* interpolant at each query, maximizing its first value."""
    x=np.array(x,float);y=np.array(y,float);stack=[]
    while len(x):
        a,b=x[0],y[0]
        if abs(b)>1.+tol:return None
        if abs(b)>=1.-tol:
            if max(abs(y-b))>1.e-8:return None
            q=np.full((2,len(query)),np.sign(b))
            break
        stack.append((a,b))
        x=x[1:];y=y[1:]
        y=(y-b)*(1.-a*x)/((1.-b*y)*(x-a))
    else:q=np.tile(np.array([[1.],[-1.]]),(1,len(query)))
    for a,b in reversed(stack):
        w=q*((query-a)/(1.-a*query))
        q=(b+w)/(1.+b*w)
    return q[np.argmax(q[:,0])]
def best(delta,eps,detail=False):
    delta=np.array(delta,float)
    z=nodes(delta)
    c=np.minimum(1.,np.tanh(.5*np.asarray(eps))/np.abs(z))
    if not detail:
        if len(z)==1:return float(one(delta[0],eps))
        if not np.any(c):return float(abs(np.prod(z)))
    query=np.r_[0.,z]
    opt=-np.inf;meta=None
    boxes=[(0,) if v==1. else ((-1,1,0) if v>0. else (1,)) for v in c]
    for choice in product(*boxes):
        a=np.array(choice);valid=a!=0
        v=extremizer(z[valid],a[valid]*c[valid],query)
        if v is None or np.any(abs(v[1:])>c+2.e-9):continue
        if opt<v[0]:
            opt=v[0];meta=v
    if meta is None or not np.isfinite(opt) or not -1.e-11<opt<1.+1.e-11:raise ValueError((delta,eps))
    return (opt,meta) if detail else float(opt)
def check_boxes():
    rng=np.random.default_rng(187052)
    rows=[]
    for j in range(180):
        eps=10**rng.uniform(-4.,-.1)
        d=rng.uniform(.00005,3.)
        val=one(d,eps);dual=one(d,eps,2)
        a=best([d],eps,True)[0];b=best([d,-d],eps)
        u=np.sort(rng.choice(np.r_[np.arange(-4.,-.02,.12),np.arange(.05,3.8,.13)],4,False))
        v,m=best(u,eps,True)
        w=best(u[::-1],eps)
        q=np.r_[0.,r(u)]
        eig=np.linalg.eigvalsh((1-m[:,None]*m)/(1-q[:,None]*q))[0]
        _,opt=optimum(eps)
        exact=np.prod(abs(r(u)))
        assert 0<=exact<=v+1.e-10 and v<=np.min(one(u,eps))+2.e-9 and opt<=val+1.e-12
        assert max(abs(a-val),abs(b-dual),abs(v-w))<2.e-8 and eig> -1.e-8
        rows.append(dict(i=j,epsilon=eps,one=abs(a-val),two=abs(b-dual),order=abs(w-v),min_eigenvalue=eig))
    dump(DEST/'box_audit.csv',rows)
    print(pd.DataFrame(rows).agg({'one':'max','two':'max','order':'max','min_eigenvalue':'min'}).to_dict())
def shifts(a,masses):
    log=np.log(np.array(masses))
    return a.mv(np.c_[log,np.zeros((len(log),2))])[:2]
def assist(a,d,sign):
    v=a.w
    dv=v.biteslope*(v.inc*v.exp_bite+1-v.inc)
    dh=2*v.biteslope*v.inc*v.head_eff
    def body(x):return np.array([x,(sign*d-dv*x)/dh,0.])
    def eq(x):return a.mv(body(x)[None,:])[0][0]+sign*d
    # Search within fixed admissible phenotype range.
    x=np.linspace(np.log(.20),np.log(2.),257)
    p=body(0.)
    h=(sign*d-dv*x)/dh
    x=x[abs(h)<=.30]
    if len(x)<2 or eq(x[0])*eq(x[-1])>0:return None
    y=body(brentq(eq,x[0],x[-1],xtol=1.e-13))
    U,V,_=a.mv(y[None,:])
    np.testing.assert_allclose([U[0],V[0]],[-sign*d,sign*d],atol=2.e-11)
    z=metrics(*y[:,None])
    return dict(x=y[0],h=y[1],kg=M0*np.exp(y[0]),bite_N=z['bite_N'][0],hip=z['hip_m'][0],bend=z['bend_rel'][0],turn=z['turn_rel'][0],U=U[0],V=V[0])
def anchor():
    a=Factorization(basis(BASELINE,designs()['log']))
    c,A,B=components(a);j=np.argmin(abs(GRID-.8));q=-A[j];g=B[j]
    x=np.round(np.arange(.20,1.80001,.001),6);x=x[x!=1.]
    pair=x[(x<1.)&(x>=.50)]
    U,V=shifts(a,x)
    ux,vx=shifts(a,pair)
    uy,vy=shifts(a,1./pair)
    rows=[];comp=[];meta=[];body=[]
    for e in EPS:
        p0,u0=optimum(e);p1,u1=optimum(e,True)
        v=one(U,e)*q+one(V,e)*g
        # Gravity-model offsets need not be exactly log symmetric.
        v2=np.array([best([s,t],e)*q+best([j,k],e)*g for s,t,j,k in zip(ux,uy,vx,vy)])
        for m,t,u,v0,v1 in zip(x,v,U,V,one(U,e)):
            rows.append(dict(eps=e,kind='individual',relative_mass=m,width=t,U=u,V=v0,reach=v1))
        for m,t,u,z in zip(pair,v2,ux,vx):
            rows.append(dict(eps=e,kind='pair',relative_mass=m,width=t,U=u,V=z,reach=np.nan))
        for name,masses in TESTS.items():
            d,b=shifts(a,masses)
            r1=best(d,e);r2=best(b,e)
            comp.append(dict(probe=name,probes=len(masses),eps=e,reach=r1,control=r2,width=q*r1+g*r2))
        for sign in (-1.,1.):
            for s,d in [(1,p0),(2,p1)]:
                if d:
                    y=assist(a,d,sign)
                    body.append(dict(eps=e,design=s,sign=sign,feasible=int(y is not None),**(y or {})))
        meta.append(dict(eps=e,delta_one=p0,normalized_one=u0,limit_one=(q+g)*u0,delta_pair=p1,normalized_pair=u1,
                    limit_symmetric=(q+g)*u1,ratio1=x[np.argmin(v)],best1=v.min(),ratio2=pair[np.argmin(v2)],best2=v2.min(),
                    change_at_half=expit(e)-.5,coefficient_first=q,coefficient_second=g))
    pd.DataFrame(rows).to_csv(DEST/'curves.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(comp).to_csv(DEST/'comparison.csv',index=False)
    pd.DataFrame(body).to_csv(DEST/'shape.csv',index=False)
    pd.DataFrame(meta).to_csv(DEST/'optimal.csv',index=False)
    print(pd.DataFrame(meta)[['eps','delta_one','limit_one','ratio1','best1','ratio2','best2']].round(6).to_string(index=False))
    print(pd.DataFrame(comp).pivot(index='probe',columns='eps',values='width')[[0,.001,.01,.05,.20]].round(5))
def transfer():
    rows=[]
    for j,w in worlds():
        a=Factorization(basis(w,designs()['log']))
        c,A,B=components(a)
        x=np.round(np.arange(.20,1.,.005),6)
        U,V=shifts(a,x)
        for e in [0.,.001,.005,.01,.05,.10,.2]:
            z=-A[:,None]*one(U,e)+B[:,None]*one(V,e)
            opt=x[z.argmin(1)]
            f={'relative_mass':opt,'oracle':z.min(1)}
            for name in ['one','half','two','three','either','close','wide','wide2','extra']:
                u,v=shifts(a,TESTS[name])
                f[name]=-A*best(u,e)+B*best(v,e)
            rows.append(pd.DataFrame(dict(world=j,f=GRID,eps=e,**f)))
    q=pd.concat(rows)
    q.to_csv(DEST/'transfers.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    q['near_better_than_two']=q.close<q.two
    q['wide_better_than_either']=q.wide<q.either
    q['wide2_better_than_either']=q.wide2<q.either
    a=q.groupby('eps').agg(n=('f','size'),near=('near_better_than_two','sum'),wide=('wide_better_than_either','sum'),
        very_wide=('wide2_better_than_either','sum'),ratio=('relative_mass','median'),
        min_r=('relative_mass','min'),max_r=('relative_mass','max'),optimal=('oracle','median'),
        close=('close','median'),either=('either','median'),two=('two','median'),three=('three','median'),balanced=('wide','median'))
    a.to_csv(DEST/'sensitivity.csv')
    print(a.round(6).to_string())
def run():
    DEST.mkdir(exist_ok=True)
    check_boxes();anchor();transfer()
if __name__=='__main__':run()
