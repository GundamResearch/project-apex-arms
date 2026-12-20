"""AG. Matched n-trial laws at fixed margins transfer to the mass gradient.
No numerical derivatives are needed for the reported widths.
"""
import numpy as np
import pandas as pd
from io_apex import *
from axes import components_3,collect_shapes,GRID,Factorization,basis,BASELINE,designs,envelope
from repeated import law,moments,D,width,tilt,panel
from functools import lru_cache
from time import perf_counter
DEST=OUT/'margins'
NS=(2,3,4,5,6,7,8,12,16,20,32,64)
SEEDS=[855961153+2357*i for i in range(8)]
def e(n):return np.tan(np.pi/(4*n))/n
def nw(n,P,Z):
    return np.minimum.reduce([(1.-P)/(1.-1./n),2*n*Z,2*n*(P-Z)])
def limits(n,P,Z):
    l=nw(n,P,Z)
    assert l.min()>0. and l.max()<=1+1.e-12
    lo=l*width(n)
    hi=np.minimum.reduce([P*0.+e(n),(1.-P)*e(n-1),P*(1.-P)])/4.
    ell=.5*P
    H=np.cosh((n-1)*np.arccosh((1.+ell)/(1.-ell)))
    h=np.minimum(hi,P/(4.*H))
    A=np.minimum.reduce([(1.-P)/(1.-ell),(P-ell)/(1.-ell),2.*Z,2.*(P-Z)])
    b=A*ell/(4.*H)
    assert np.min(h-b)>-1.e-13 and np.min(hi-lo)>-1.e-13
    return lo,hi,b,h
def source(a):
    _,s,_,N=collect_shapes(a.m)
    C,W,U,V=components_3(a,s,N)
    u=-U[0];v=V[0];P=np.exp(-a.t);Z=np.exp(-a.s)
    assert u>0 and v>0 and np.min(W)>=-1.e-13 and np.all((Z>0)&(P>Z)&(P<1.))
    return P,Z,W/Z,C[:,0],u,v
def hidden_piece(n,u,v):
    x,y=law(n)
    for z in [x,y]:np.testing.assert_allclose(moments(z)[:2],[1./n,.5/n],rtol=1.e-11)
    return .5*(D(x,u,v)+D(y,u,v))
def centre(n,weight,P,Z,G,C,u,v):
    d=hidden_piece(n,u,v)
    non=1.-weight
    p=P-weight/n;z=Z-weight/(2*n)
    s=non-p+z
    assert min(z.min(),s.min(),(p-z).min(),(non-p).min())>-1.e-14
    p=np.clip(p,0.,non);z=np.clip(z,0.,p);s=non-p+z
    pl=np.divide(z,s,out=np.zeros_like(z),where=s>1.e-15)
    qu=np.divide(z,p,out=np.zeros_like(z),where=p>1.e-15)
    low=C+G@(weight*d-u*z*(1.-pl))
    high=C+G@(weight*d+v*z*(1.-qu))
    return low,high,(s,pl,p,qu)
def pair_model(n,P,Z,G,C,u,v):
    x,y=law(n)
    # The two signs can have different support sizes for odd n. Use
    # a zero-weight atom for rectangular storage only.
    if len(x)<len(y):x=np.vstack([x,[0.,.5,.5]])
    if len(y)<len(x):y=np.vstack([y,[0.,.5,.5]])
    lam=nw(n,P,Z)
    for i in range(41):
        frac=2.**(-i)
        w=lam*frac
        low,high,(s,pl,p,qu)=centre(n,w,P,Z,G,C,u,v)
        if low<0.<high:break
    else:raise ValueError('not centered')
    b=-low/(high-low)
    def make(z):
        out=[]
        for j in range(len(P)):
            bk=np.array([[(1.-b)*s[j],pl[j],1.],[(1.-b)*(1.-w[j]-s[j]),1.,0.],
                         [b*p[j],1.,qu[j]],[b*(1.-w[j]-p[j]),0.,0.]])
            assert np.min(bk)>-1.e-14
            out.append(np.r_[z*[w[j],1.,1.],np.maximum(bk,0.)])
        return np.stack(out)
    return np.stack([make(x),make(y)]),dict(frac=frac,balance=b,low=low,high=high)
def arch(n,a,k):
    P,Z,M,C,u,v=source(a);G=M[k]
    pair,tag=pair_model(n,P,Z,G,C[k],u,v)
    sig=[];err=0.;g=[]
    for entry in pair:
        w,p,q=entry.transpose(2,0,1)
        for b,t in [(w.sum(1),1.),((w*p).sum(1),P),((w*p*q).sum(1),Z)]:
            err=max(err,abs(b-t).max())
        slope=C[k]+G@np.array([D(m,u,v) for m in entry])
        g.append(slope)
        # Log replacement of a rare shifted body in the resident field.
        stock,n0=a.inputs(float(GRID[k]))
        _,_,pay,_=a._parts(stock,n0)
        steps=np.array([[-2.e-6,0.,0.],[2.e-6,0.,0.]])
        U,V,rate=a.mv(steps)
        ref=a.evaluate(steps,a.t)
        kernel=np.stack([np.sum(w*tilt(p,s)*tilt(q,t),axis=1) for s,t in zip(U,V)])*rate[:,None]
        charges=ref[:,a.n:2*a.n]*(kernel/ref[:,:a.n])
        den=1.+a.w.interference*n0+(charges@stock)/ref[:,2*a.n+1]
        value=a.w.survival+(1.-a.w.survival)*((charges@pay)/(ref[:,2*a.n]*den))**a.w.selection
        sig.append(float(np.diff(np.log(value))[0]/4.e-6))
    target=tag['frac']*v*(G@limits(n,P,Z)[0])
    assert err<1.e-12 and g[0]<0<g[1] and abs(sum(g))<1.e-12 and abs(g[1]-g[0]-target)<1.e-12
    assert max(abs(np.array(g)-sig))<2.e-6
    # Check every profile after weighting. The background is common in
    # the constructed arrays, down to its last stored bit.
    np.testing.assert_array_equal(pair[0,:,-4:,:],pair[1,:,-4:,:])
    ref=[]
    for t in pair:
        assert np.ptp(t[:,:-4,1:],axis=0).max()==0.
        _,A=panel(n,*t[0,:-4,1:].T)
        ref.append(t[:,:-4,0]@A.T)
    ce=abs(ref[0]-ref[1]).max()
    assert ce<5.e-13
    if n<=8:
        for lhs,rhs in zip(*pair):
            t=panel(n,*lhs[:,1:].T)[1]@lhs[:,0];j=panel(n,*rhs[:,1:].T)[1]@rhs[:,0]
            ce=max(ce,abs(t-j).max())
    np.savez_compressed(DEST/f'pair_{n:02d}.npz',law=pair,P=P,Z=Z,G=G,C=C[k],u=u,v=v)
    return dict(n=n,**tag,lower=g[0],upper=g[1],observed_gap=g[1]-g[0],constructible=target,weight_error=err,records=ref[0].size,count_error=ce,
          derivative_error=max(abs(np.array(g)-sig)))
def bounded(n,P,Z,ell):
    c=.5*((1.+ell)-(1.-ell)*np.cos(np.arange(n)*np.pi/(n-1)))
    a=np.array([1./(x*x*np.prod(x-c[c!=x])) for x in c])
    a/=abs(a).sum()
    weights=(a[:,None]*np.array([.25,-.5,.25])).ravel()
    p=np.repeat(c,3);q=np.tile([0.,.5,1.],len(c))
    lam=min((1-P)/(1-ell),(P-ell)/(1-ell),2*Z,2*(P-Z))
    S=abs(a)@c
    H=np.cosh((n-1)*np.arccosh((1.+ell)/(1.-ell)))
    pb=(P-lam*S)/(1.-lam);qb=(Z-lam*S/2)/((1.-lam)*pb)
    assert ell-1.e-12<=pb<=1.+1.e-12 and -1.e-12<=qb<=1.+1.e-12
    atoms=np.column_stack([2*lam*abs(weights),p,q])
    x,y=[np.vstack([atoms[sign*weights>0],[1.-lam,pb,qb]]) for sign in [1,-1]]
    for v in (x,y):
        A,B,*_=moments(v)
        assert abs(A-P)<1.e-12 and abs(B-Z)<1.e-12
    gap=abs(D(x)-D(y));ex=lam*S/(4*H)
    obs=[]
    for m in (x,y):obs.append(panel(n,*m[:,1:].T)[1]@m[:,0])
    assert abs(gap-ex)<5.e-13 and abs(obs[0]-obs[1]).max()<5.e-13
    return dict(n=n,P=P,Z=Z,floor=ell,formula=ex,actual=gap,error=abs(gap-ex),records=abs(obs[0]-obs[1]).max())
def trial(j,w):
    a=Factorization(basis(w,designs()['log']))
    P,Z,M,C,u,v=source(a)
    base=C+M@(Z*(-u*(1-P)+v*(1.-Z/P)))
    low=C+M@(-u*Z*(1-P)/(1-P+Z))
    high=C+M@(v*Z*(1.-Z/P))
    assert np.min(base-low)>-1.e-12 and np.min(high-base)>-1.e-12
    factor=np.pi*v/16.*(M@(1-P))
    frames=[]
    for n in NS:
        lo,hi,b,h=[v*(M@r) for r in limits(n,P,Z)]
        t=np.full(len(C),np.nan)
        ambiguous=(low<0.)&(high>0.)
        left=ambiguous.copy()
        l=nw(n,P,Z)
        for b0 in range(41):
            if not left.any():break
            a0=2.**(-b0)
            x,y,_=centre(n,a0*l,P,Z,M,C,u,v)
            took=left&(x<0.)&(y>0.)
            t[took]=a0;left[took]=False
        assert not left.any()
        frames.append(pd.DataFrame(dict(world=j,f=GRID,n=n,g=base,g_min=low,g_max=high,ambiguous=ambiguous.astype(int),L=lo,U=hi,L_floor=b,U_floor=h,
                  asymptotic=factor,centered_frac=t,achieved=np.where(ambiguous,t*lo,0.))))
    return pd.concat(frames)
def main():
    DEST.mkdir(exist_ok=True)
    a=Factorization(basis(BASELINE,designs()['log']))
    k=np.argmin(abs(GRID-.735))
    z=pd.DataFrame([arch(n,a,k) for n in NS])
    z.to_csv(DEST/'witness.csv',index=False)
    p=np.exp(-a.t);r=np.exp(-a.s)
    bd=pd.DataFrame([bounded(n,p[j],r[j],.5*p[j]) for n in [2,3,5,8,12] for j in range(len(p))])
    bd.to_csv(DEST/'bounded.csv',index=False)
    design=[(-1,BASELINE)]+[(8*i+j,w) for i,s in enumerate(SEEDS) for j,w in enumerate(envelope(3,s))]
    q=pd.concat([trial(i,w) for i,w in design])
    q.to_csv(DEST/'bounds.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    u=q[q.world.eq(-1)&q.f.eq(.735)]
    u.to_csv(DEST/'anchor.csv',index=False)
    np.testing.assert_allclose(z.observed_gap,u.achieved,atol=1.e-13,rtol=1.e-12)
    w=q[q.world>=0]
    g=w.groupby('n').agg(cells=('f','size'),ambiguous=('ambiguous','sum'),unit=('centered_frac',lambda s:(s==1.).sum()),
               median_achieved=('achieved',lambda s:s[s>0.].median()),median_low=('L','median'),median_high=('U','median'),
               wide=('U',lambda s:(s>.01).sum()),wide_floor=('U_floor',lambda s:(s>.01).sum()),
               strong=('achieved',lambda s:(s>.01).sum()),largest=('U','max'))
    g.to_csv(DEST/'context.csv')
    info=dict(seeds=SEEDS,counts=int(z.records.sum()),max_record_error=float(z.count_error.max()),max_weight_error=float(z.weight_error.max()),
        max_slope_error=float(z.derivative_error.max()),floor_count_error=float(bd.records.max()),floor_error=float(bd.error.max()),
        columns=['probability','reach','conditional control'],arm_order=['lower','upper'],context=.735,stored=NS)
    put(DEST/'design.json',info)
    print(u[['n','L','U','U_floor','asymptotic','achieved']].round(9).to_string(index=False))
    print(g[['ambiguous','unit','strong','wide','wide_floor','largest']])
    print(info)
if __name__=='__main__':main()
