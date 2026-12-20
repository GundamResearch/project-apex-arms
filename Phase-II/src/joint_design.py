"""AM. Directed capture experiments with a fixed total budget across 88 cells.
No observations of real or fossil hunting rates are used here.
"""
import numpy as np,pandas as pd
from scipy.optimize import brentq
from functools import lru_cache
from itertools import product
from io_apex import *
from dependence import PathLaw,Pair,components_3,differential,GRID,collect_shapes
from probe_trial import Factorization,basis,BASELINE,designs,worlds
from sampling import Elliptic,allocate
from mechanics import metrics,M0
from hidden import Hidden
from probes import law,curve,slopes
DEST=OUT/'joint_design'
RNG=603554893
NALL=[4096,65536,1048576]
SCALES=[.2,.4,.6,.8,1.]
SETS=[[1.],[.5,1.],[.32,.68,1.]]
QUERIES=[('x',.735),('x',.80),('h',.90),('z',.80)]
def magnitudes(t):
    y=t**2
    return np.array([np.prod(np.delete(y,i)/np.delete(y-v,i)) for i,v in enumerate(y)])
def divided(t):
    u=t*t
    m=len(t)
    c=np.poly(u)
    p=np.prod(u)
    def den(x):
        # product of 1-x*t^2, using ascending powers.
        return np.polynomial.polynomial.polyval(x,c)
    def F(x):return (p*x**m)/den(x)
    def G(x,y):
        poly=0.
        for j in range(m):
            z=sum((x**(m-j-1-i)*y**i) for i in range(m-j))
            poly+=c[j]*(x*y)**j*z
        return p*poly/(den(x)*den(y))
    return F,G
def mult(*intervals):
    a,b=intervals[0]
    for c,d in intervals[1:]:
        l,r=a*c,b*d
        a,b=np.minimum(np.minimum(l,r),np.minimum(a*d,b*c)),np.maximum(np.maximum(l,r),np.maximum(a*d,b*c))
    return a,b
def box(d,n,col=False):
    v=np.linspace(-abs(d),abs(d),n+1 if d!=0 else 2)
    if col:v=v[:,None]
    a,b=v[:-1],v[1:]
    v0=np.where(a*b<=0.,0.,np.minimum(a*a,b*b))
    return a,b,(v0,np.maximum(a*a,b*b)),(d-b,d-a)
def enclosure(a,b,t,n=80):
    A,A1,x,u=box(a,n,True)
    B,B1,y,v=box(b,n,False)
    F,G=divided(t)
    l1,h1=mult(u,(F(x[0]),F(x[1])))
    l2,h2=mult(v,(F(y[0]),F(y[1])))
    l3,h3=mult(u,v,(A+B,A1+B1),(G(x[0],y[0]),G(x[1],y[1])))
    lo,hi=(l1+l2-h3).min(),(h1+h2-l3).max()
    if len(t)%2==0:lo,hi=-hi,-lo
    return np.array([lo-1.e-12,hi+1.e-12])
def bounds(Z,uv):
    lo=Z[None,:]*np.exp(np.minimum(uv,0.).sum(1)[:,None])
    hi=Z[None,:]*np.exp(np.maximum(uv,0.).sum(1)[:,None])
    middle=np.clip(.5,lo,hi)
    return np.sqrt(middle*(1.-middle))
def beta_terms(beta,shape,Z,weights):
    gamma=max(abs(beta));a,b=beta/gamma
    steps,ratio=shape
    t=ratio*np.asarray(SETS[steps-1])
    lo,hi=enclosure(a,b,t)
    shift=np.r_[t,-t]
    uv=2.*np.arctanh(shift[:,None]*np.array([a,b]))
    coef=np.tile(magnitudes(t),2)*gamma/(4.*shift)
    mat=coef[:,None]*(weights/Z)[None,:]
    amp=abs(mat)*bounds(Z,uv)
    center=(lo+hi)*weights.sum()*gamma/4.
    radius=(hi-lo)*weights.sum()*gamma/4.
    return dict(uv=uv,mat=mat,amp=amp,bias=center,wd=radius,tag='%d@%.6f'%(steps,t[-1]))
def dims(beta,form):
    if form=='joint':return [np.array(beta)]
    return [np.eye(2)[j]*s for j,s in enumerate(beta) if abs(s)>1.e-13]
def build(beta,D,form,Z,W):
    terms=[[beta_terms(b,(k,f*np.tanh(.5*D)),Z,W) for k in [1,2,3] for f in SCALES] for b in dims(beta,form)]
    for group in product(*terms):
        a={k:np.vstack([v[k] for v in group]) for k in ['uv','mat','amp']}
        for k in ['bias','wd']:a[k]=sum(x[k] for x in group)
        a['tag']='_'.join(x['tag'] for x in group)
        a['raw']=form
        yield a
def pick(beta,D,form,Z,W):
    best={n:(np.inf,None) for n in NALL}
    for v in build(beta,D,form,Z,W):
        z=v['amp'].ravel()
        for n in NALL:
            assert len(z)<n
            if np.hypot(z.sum()/np.sqrt(n),v['wd'])>=best[n][0]:continue
            alloc=allocate(z,n)
            sd=np.sqrt((z**2/alloc).sum())
            bound=np.hypot(sd,v['wd'])
            if bound<best[n][0]:best[n]=(bound,dict(**v,sd=sd,count=alloc.reshape(v['amp'].shape)))
    return best
def lower(beta,form,Z,W,n,D):
    a,b=abs(beta)
    if form=='joint' or min(a,b)<1.e-13:scale=(1.-Z)*max(a,b)
    else:
        p=np.clip(np.sqrt(Z*b/a),Z,1.)
        scale=a*(1.-p)+b*(1.-Z/p)
    return Elliptic(D).lower(n)['lower']*(W@scale)
def observation(a,beta,ref,C,W,U,V,idx,kind,arm):
    P=np.exp(-a.t);Q=np.exp(a.t-a.s)
    if kind=='AK':
        model=Pair(a,PathLaw(a.w))
        def rates(uv):
            _,_,z,h=model.joint(*uv.T)
            return z+arm*h
        base,half=model.gradient(C,W,U,V)
        return rates,(base+arm*half)[idx,ref]
    if kind=='AI':
        pars=law(a,'two',.90,'up' if arm>0 else 'down')
        # Direct evaluation of shifted logits from the prescribed functions.
        from probes import value
        from scipy.special import expit,logit
        def rates(uv):
            return np.prod([expit(logit(p)[None,:]+value(k,*u)[:,None]) for p,k,u in zip([P,Q],uv.T,pars)],axis=0)
        f=slopes(pars)
    else:
        h=Hidden(.25*(arm>0),.25*(arm<0))
        def rates(uv):
            out=[]
            for k,(p,l,r,t) in zip(uv.T,h.values(a)):
                u=np.exp(-k[:,None])
                out.append((1.-t)*l/(l+(1.-l)*u)+t*r/(r+(1.-r)*u))
            return out[0]*out[1]
        f=np.array([1.-h.first,1.-h.second])
    return rates,C[idx,ref]+W[idx]@((1.-P)*f[0]*U[ref]+(1.-Q)*f[1]*V[ref])
def exercise(a,Y,q,B,N):
    C,W,U,V,idx,ref=Y
    rng=np.random.default_rng(N)
    beta=np.array([U[ref],V[ref]])
    rows=[]
    for kind,arm in [('ordinary',0)]+list(product(['AF','AI','AK'],[-1,1])):
        rates,truth=observation(a,beta,ref,C,W,U,V,idx,kind,arm)
        p=rates(q['uv'])
        np.testing.assert_allclose(rates(np.zeros((1,2)))[0],np.exp(-a.s),atol=2.e-14)
        n=q['count'];mat=q['mat']
        assert np.all((p>0.)&(p<1.))
        eta=C[idx,ref]-q['bias']
        mu=eta+np.sum(mat*p)
        sd=np.sqrt(np.sum(mat**2*p*(1.-p)/n))
        assert abs(mu-truth)<q['wd']+1.e-10 and sd<q['sd']+1.e-10
        sims=[]
        for j in range(0,B,256):
            values=rng.binomial(n,p,size=(min(256,B-j),)+n.shape)
            sims.extend(eta+np.sum((values/n)*mat,axis=(1,2)))
        e=np.array(sims)-truth
        rows.append(dict(model=kind,arm=arm,g=truth,bias=mu-truth,sd=sd,rmse=np.hypot(sd,mu-truth),
             mc_mean=np.mean(sims),mc_sd=np.std(sims),mc_rmse=np.mean(e**2)**.5,
             error_rate=np.mean(np.array(sims)*truth<0),replicates=B,seed=N))
    return rows
def realize(a,t,u,v):
    w=a.w
    sv=w.biteslope*(w.inc*w.exp_bite+1.-w.inc)
    sh=w.biteslope*2.*w.inc*w.head_eff
    def h(x):return (v-sv*x)/sh
    def eq(x):return a.mv(np.array([[x,h(x),0.]]))[0][0]-u
    l=max(-.5,(v-.30*sh)/sv)
    r=min(.5,(v+.30*sh)/sv)
    if l>=r or eq(l)*eq(r)>0:return dict(node=t,u=u,v=v,found=0)
    x=brentq(eq,l,r,xtol=1.e-13)
    H=h(x)
    p,q,_=a.mv(np.array([[x,H,0.]]))
    err=max(abs(p[0]-u),abs(q[0]-v))
    assert err<1.e-11
    y=metrics(x,H,0.)
    return dict(node=t,u=u,v=v,found=1,x=x,h=H,z=0.,err=err,kg=y['kg'][0],width=y['width_m'][0],turn=y['turn_rel'][0],bite=y['bite_N'][0])

def check_intervals():
    rng=np.random.default_rng(57552011)
    out=[]
    for i in range(144):
        a,b=rng.uniform(-1.,1.,2)
        if i%6==0:b=0.
        if i%6==1:b=a
        if i%6==2:b=-a
        m=1+i%3
        r=rng.uniform(.015,.48)
        t=r*np.array(SETS[m-1])
        f=magnitudes(t)
        lo,hi=enclosure(a,b,t)
        A=rng.uniform(-abs(a),abs(a),768)
        B=rng.uniform(-abs(b),abs(b),768)
        if i%6==1:B=A
        if i%6==2:B=-A
        c,d=np.meshgrid([-a,0.,a],[-b,0.,b])
        A=np.r_[A,c.ravel()];B=np.r_[B,d.ravel()]
        def Z(y):return (1.+a*y)*(1.+b*y)/((1.+A[:,None]*y)*(1.+B[:,None]*y))
        obs=(Z(t)-Z(-t))@(f/(2.*t))-(a-A+b-B)
        F,G=divided(t)
        pred=(-1.)**(m-1)*((a-A)*F(A**2)+(b-B)*F(B**2)-(a-A)*(b-B)*(A+B)*G(A**2,B**2))
        err=abs(pred-obs).max()
        assert err<5.e-12 and lo<=obs.min() and hi>=obs.max()
        other=enclosure(a,b,t,n=160)
        assert other[0]>=lo-1.e-12 and other[1]<=hi+1.e-12
        out.append(dict(index=i,n=len(A),m=m,tmax=r,a=a,b=b,lower=lo,upper=hi,observed_lo=obs.min(),observed_hi=obs.max(),
                   error=err,divided=(other[1]-other[0])/(hi-lo)))
    dump(DEST/'enclosures.csv',out)
    print('enclosure',sum(r['n'] for r in out),max(r['error'] for r in out))
def asymptote():
    rows=[]
    for i,w in [(-1,BASELINE),*worlds()]:
        a=Factorization(basis(w,designs()['log']))
        _,S,_,N=collect_shapes(a.m)
        C,W,U,V=components_3(a,S,N)
        s=W@np.sqrt(np.expm1(a.s))
        for j,trait in enumerate('xhz'):
            b=abs(np.array([U[j],V[j]]))
            for D in [.2,1.]:
                c=s/(2.*Elliptic(D).width)
                rows.append(pd.DataFrame(dict(world=i,trait=trait,D=D,f=GRID,S=s,reach=U[j],control=V[j],joint=c*b.max(),
                      axes=c*b.sum(),mse_ratio=(max(b)/b.sum())**2)))
    t=pd.concat(rows)
    t.to_csv(DEST/'leading.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    u=t.drop_duplicates(['world','trait'])
    print(u[u.world>=0].groupby('trait').mse_ratio.agg(['min','median','max']).to_string())
def run():
    DEST.mkdir(exist_ok=True)
    check_intervals();asymptote()
    a=Factorization(basis(BASELINE,designs()['log']))
    _,S,_,N=collect_shapes(a.m)
    C,W,U,V=components_3(a,S,N)
    Z=np.exp(-a.s)
    designs_out=[];allocations=[];bodies=[];trials=[]
    for k,(trait,f) in enumerate(QUERIES):
        idx=np.argmin(abs(GRID-f));ref='xhz'.index(trait)
        assert abs(GRID[idx]-f)<1.e-9
        beta=np.array([U[ref],V[ref]])
        for D in [.20,1.]:
            B={name:pick(beta,D,name,Z,W[idx]) for name in ('axes','joint')}
            for n in NALL:
                for name in ('axes','joint'):
                    score,q=B[name][n]
                    if name=='joint' and B['axes'][n][0]<score:score,q=B['axes'][n]
                    lo=lower(beta,name,Z,W[idx],n,D)
                    assert score>lo and q['count'].sum()==n
                    info=dict(plan=len(designs_out),trait=trait,f=f,D=D,N=n,scheme=name)
                    designs_out.append(dict(**info,beta1=beta[0],beta2=beta[1],rule=q['raw'],nodes=len(q['uv']),spec=q['tag'],lower=lo,
                        upper=score,radius=q['wd'],sd=q['sd'],bias_center=q['bias'],C=C[idx,ref]))
                    if D==.20:
                        for i,(u,v) in enumerate(q['uv']):
                            bodies.append(dict(**info,**realize(a,i,u,v)))
                        sim=exercise(a,(C,W,U,V,idx,ref),q,4096,RNG+info['plan'])
                        trials.extend([dict(**info,**v) for v in sim])
                    for i,(u,v) in enumerate(q['uv']):
                        allocations.append(pd.DataFrame(dict(plan=info['plan'],node=i,cell=np.arange(a.n),u=u,v=v,w=q['mat'][i],n=q['count'][i],Z=Z)))
        print('done',trait,f,flush=True)
    pd.concat(allocations).to_csv(DEST/'allocations.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    t=pd.DataFrame(designs_out);v=pd.DataFrame(trials);b=pd.DataFrame(bodies)
    t.to_csv(DEST/'plans.csv',index=False)
    v.to_csv(DEST/'trials.csv',index=False)
    b.to_csv(DEST/'bodies.csv',index=False)
    print(t[t.D.eq(.20)][['scheme','trait','f','N','rule','nodes','lower','upper','radius','sd']].round(6).to_string(index=False))
    print(v[v.scheme.eq('joint')&((v.model.eq('AK')&v.trait.eq('h'))|(v.model.eq('AI')&v.f.eq(.8)&v.trait.eq('x'))|(v.model.eq('AF')&v.f.eq(.735)))][['trait','f','model','arm','N','g','bias','sd','error_rate']].round(6).to_string(index=False))
    status=dict(seed=RNG,plans=len(t),records=len(v),scored=int(v.replicates.sum()),equivalent=int((v.replicates*v.N).sum()),
        outside=int((b.found==0).sum()),checked=len(b),err=b.err.max(),min_kg=b.kg.min(),max_kg=b.kg.max())
    put(DEST/'summary.json',status);print(status)
if __name__=='__main__':run()
