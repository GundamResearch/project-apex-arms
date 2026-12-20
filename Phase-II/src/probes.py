"""AI. Response curves for latent encounter probabilities under a common log-odds shift.
All functions treat d as an increment, not as an observed probability.
"""
import numpy as np
from scipy.special import expit,logit
from numpy.polynomial import Polynomial
from io_apex import *
from functools import lru_cache
from dataclasses import dataclass
from hidden import direct,components,Factorization,basis,designs,BASELINE,WORK,cc,C,addon,has_simd,direct_lib
from design import envelope
import pandas as pd
import hashlib
DEST=OUT/'probes'
OBSERVATIONS={'zero':(),'one':(.2,),'two':(.2,.5),'three':(.2,.5,.80),'close':(.95,),'either':(.95,1.05),
    'fifth':(.8,),'half':(.5,),'other':(1.20,),'extra':(.2,.5,.8,.95)}
def probe_body(a,key,dev=False):
    x=np.log(np.array(OBSERVATIONS[key],float))
    return np.column_stack([x,x*(.06 if dev else 0.),x*(-.04 if dev else 0.)])
def r(d):return -np.tanh(np.asarray(d)/4.)
def nodes(d):
    s=np.asarray(d,dtype=float)
    if np.min(np.abs(s),initial=1.)<1.e-11 or len(np.unique(s))<len(s):raise ValueError('deduplicate probes first')
    return r(s)
def kernel(z,b):
    x=np.asarray(z)
    out=np.ones_like(x,dtype=np.result_type(x,float))
    for y in b:out*=(x-y)/(1.-x*y)
    return out
def width(d):return float(abs(np.prod(nodes(d))))
def logit_width(delta,d):
    arr=np.r_[0.,d]
    return 4.*np.arctanh(np.prod(abs(np.tanh((np.asarray(delta)[...,None]-arr)/4.)),axis=-1))
def value(delta,b,sign):
    z=r(delta)
    return .5*np.asarray(delta)+2.*np.arctanh(z*kernel(z,b)*sign)
def law(a,key,eta,side,dev=False):
    if side not in ('down','up'):raise ValueError('side')
    x=probe_body(a,key,dev)
    if len(x):u,v,_=a.mv(x)
    else:u,v=np.empty(0),np.empty(0)
    out=[]
    for sign,d in zip((1.,-1.),(u,v)):
        b=nodes(d);orient=-1 if side=='down' else 1
        s=eta*orient*sign*np.sign(kernel(0.,b))
        out.append((b,float(s)))
    return out
def slopes(channels):
    return np.array([.5*(1.-s*kernel(0.,b)) for b,s in channels])
def curve(a,channels,y):
    delta=a.mv(y)
    T=[]
    for base,d,(b,s) in zip((a.t,a.s-a.t),delta[:2],channels):
        P=np.exp(-base)
        T.append(expit(logit(P)[None,:]+value(d,b,s)[:,None]))
    return T
def full(a,channels,y):
    q=a.evaluate(y,a.t)
    t=curve(a,channels,y)
    prob=t[0]*t[1]*a.mv(y)[2][:,None]
    q[:,a.n:2*a.n]*=prob/q[:,:a.n]
    q[:,:a.n]=prob
    return q
def circle_mixture(P,b,sign,n):
    """Positive quadrature for the probability law in the proof.
    Integrate on half a circle by symmetry and exclude endpoints.
    """
    theta=np.pi*(np.arange(n)+.5)/n
    z=np.exp(1j*theta)
    m=2.*P-1.
    p=.5*(1.+z.real)
    t=z*sign*kernel(z,b)
    w=(m+t)/(1.+m*t)
    F=(1.+z*w)/(1.-z*w)
    weight=F.real/n
    assert np.min(weight)>=0.
    return p,weight
def atoms(P,b,sign):
    """When |sign|=1 the witness is a finite measure.
    Find poles of F as polynomial roots, take their residues.
    """
    assert abs(sign)==1.
    m=2.*P-1.
    z=Polynomial([0.,1.])
    num=Polynomial([sign]);den=Polynomial([1.])
    for t in b:num*=z-t;den*=1.-z*t
    up,down=m*den+z*num,den+m*z*num
    A=down+z*up;B=down-z*up
    roots=B.roots()
    np.testing.assert_allclose(np.abs(roots),1.,atol=2.e-10)
    weight=-A(roots)/(2.*roots*B.deriv()(roots))
    assert abs(weight.imag).max()<1.e-8 and np.min(weight.real)>0.
    p=np.clip(.5*(1.+roots.real),0.,1.)
    return p,weight.real
def explicit(p,w,delta):
    b=np.exp(-np.asarray(delta)[:,None])
    return (p/(p+(1.-p)*b))@w
def interval(x,y,query=0.,tol=1.e-10):
    """Condition h on exact evaluations of h at given real arguments.
    The node order is part of numerical conditioning, not mathematics.
    """
    x=np.array(x,float);y=np.array(y,float)
    if np.any(np.abs(x)>=1.) or abs(query)>=1. or len(np.unique(x))!=len(x):raise ValueError
    stack=[]
    while len(x)>0:
        a=x[0];p=y[0]
        if not np.isfinite(y).all() or np.max(abs(y))>1.+tol:raise ValueError('infeasible')
        if abs(p)>=1.-tol:
            if np.max(abs(y-p))>100*tol:raise ValueError('infeasible')
            ends=np.array([p,p])
            break
        stack.append((a,p))
        x=x[1:]
        y=((y[1:]-p)/(1.-p*y[1:]))*((1.-a*x)/(x-a))
    else:ends=np.array([-1.,1.])
    for a,p in reversed(stack):
        z=ends*((query-a)/(1.-a*query))
        ends=(p+z)/(1.+p*z)
    return np.sort(ends)
def derivative_range(delta,increments):
    d=np.array(delta,float)
    b=nodes(d)
    y=np.tanh(.5*(np.asarray(increments)-.5*d))/b
    return .5*(1.-interval(b,y)[::-1])
def one_bound(P,d,Q):
    """Independent Cauchy-Schwarz bounds from moments of the tilted measure."""
    x=np.expm1(d)
    a=P*np.exp(d)*(Q-P)/(x*Q)
    b=(1.-P)*(Q-P)/(x*(1-Q))
    return np.sort([a,b])/(P*(1.-P))
def rational_checks():
    rng=np.random.default_rng(388251)
    rows=[]
    for i in range(360):
        p=rng.uniform(.0001,.9999,rng.integers(2,40))
        w=rng.dirichlet(np.ones(len(p)));P=p@w
        d=rng.choice([-1.,1.])*rng.uniform(.08,4.)
        Q=explicit(p,w,[d])[0]
        a1=one_bound(P,d,Q)
        a2=derivative_range([d],[logit(Q)-logit(P)])
        real=w@(p*(1.-p))/(P*(1.-P))
        assert a1[0]-1.e-11<real<a1[1]+1.e-11
        dev=abs(a1-a2).max()
        probes=np.array([d,-.46*d,1.65*d]) if i%2==0 else np.array([-2.,-.5,.6,1.8])
        prop=explicit(p,w,probes)
        shifts=logit(prop)-logit(P)
        bounds=derivative_range(probes,shifts)
        assert bounds[0]-1.e-9<=real<=bounds[1]+1.e-9
        wmax=width(probes)
        assert bounds[1]-bounds[0]<=wmax+1.e-10
        centered=derivative_range(probes,.5*probes)
        np.testing.assert_allclose(centered,[.5-wmax/2,.5+wmax/2],atol=1.e-13)
        redo=derivative_range(probes[::-1],shifts[::-1])
        # Directly test more than one shifted prediction bound.
        test=np.linspace(-5.,5.,101)
        sharp=value(test,nodes(probes),1.)-value(test,nodes(probes),-1.)
        err=max(abs(abs(sharp)-logit_width(test,probes)))
        rows.append(dict(trial=i,nodes=len(probes),P=P,g=real,lo=bounds[0],hi=bounds[1],upper=wmax,
            one_error=dev,permutation=abs(redo-bounds).max(),sharpness=err))
    return pd.DataFrame(rows)
@lru_cache(maxsize=2)
def library(vector):
    def read(k):return (ROOT/'src'/k).read_text('utf8')
    base=read('individuals.c');s=read('direct.h')
    s=s.replace('const double u=exp(-U),v=exp(-V),com=', '''const double *nodes=size+m->g;
    const double u=exp(-calibrated(U,nodes)),v=exp(-calibrated(V,nodes+10)),com=''')
    t=read('probes.h')+'\n'+s
    lo=base.index('static inline void interpolate(');hi=base.index('API void evaluate_bodies(')
    text='\n'.join([read('draws.h'),base[:lo],t,base[hi:],read('quantitative.c')])
    path=WORK/('probes_'+hashlib.sha256(text.encode()).hexdigest()[:12]+'.c')
    WORK.mkdir(exist_ok=True,parents=True)
    if not path.exists():path.write_bytes(text.encode())
    sim=C.CDLL(str(cc(vector,path)))
    old=addon(vector).quantitative
    sim.quantitative.argtypes=old.argtypes;sim.quantitative.restype=old.restype
    sim.evaluate_bodies.argtypes=[C.c_void_p]*5;sim.evaluate_bodies.restype=None
    return sim
def engine_i(a,params,vector=None):
    q=direct(a,a.t,vector);m=q.m
    t=np.zeros((2,10))
    for i,(b,s) in enumerate(params):
        assert len(b)<=8
        t[i,:2]=[len(b),s];t[i,2:2+len(b)]=b
    m.table=np.ascontiguousarray(np.r_[m.table,t.ravel()])
    m.dll=q.dll=library(m.vector)
    return q
def verify_quadrature():
    a=Factorization(basis(BASELINE,designs()['log']))
    rows=[];physical=np.c_[np.log([.2,.35,.50,.65,.8,1.,1.2]),np.zeros((7,2))]
    for key in ['one','two','three','close','extra']:
        for channel in [0,1]:
            shifts=a.mv(physical)[channel]
            P=np.exp(-(a.s-a.t if channel else a.t))
            for index in [int(P.argmin()),int(P.argmax()),int(abs(P-.5).argmin())]:
                x=P[index]
                for eta in [.90,1.]:
                    for label in ['down','up']:
                        b,s=law(a,key,eta,label)[channel]
                        if eta<1.:
                            n=1024
                            while True:
                                p,w=circle_mixture(x,b,s,n)
                                if abs(w.sum()-1)<2.e-12 and abs(p@w-x)<3.e-12:break
                                if n>=2**21:raise ArithmeticError((key,x,s,w.sum()))
                                n*=2
                        else:p,w=atoms(x,b,s)
                        agg=explicit(p,w,shifts)
                        formula=expit(logit(x)+value(shifts,b,s))
                        ae=float(np.max(abs(agg-formula)))
                        e=abs(w@(p*(1.-p))/(x*(1.-x))-.5*(1.-s*kernel(0.,b)))
                        rows.append(dict(probes=key,stage=channel,index=index,P=x,eta=eta,side=label,n=len(w),prob=ae,slope=e,mass=abs(w.sum()-1.)))
    q=pd.DataFrame(rows)
    assert q[['prob','mass','slope']].max().max()<2.e-9
    return q
def check_physics(count=256):
    rows=[]
    rng=np.random.default_rng(7925069)
    for case,w in enumerate([BASELINE]+envelope(3,850671683)):
        a=Factorization(basis(w,designs()['log']))
        for key,dev in [('one',False),('two',False),('two',True),('three',False),('close',False),('extra',False)]:
            known=np.vstack([np.zeros(3),probe_body(a,key,dev)])
            terms=[]
            for side in ('down','up'):
                param=law(a,key,.90,side,dev)
                terms.append(curve(a,param,known))
                for vector in ([False,True] if has_simd() else [False]):
                    m=engine_i(a,param,vector)
                    lo,hi=m.m.bounds.T
                    y=np.vstack([known,rng.uniform(lo,hi,size=(count,3)),lo,hi])
                    b=m.m.evaluate(y)
                    z=full(a,param,y)
                    err=(abs(b-z)/np.maximum(1.e-15,abs(z))).max()
                    assert err<2.e-10
                    rows.append(dict(case=case,probes=key,dev=int(dev),side=side,vector=int(vector),count=len(y),relative=err))
            gap=np.max(abs(np.array(terms[0])-np.array(terms[1])))
            assert gap<5.e-14
            for row in rows[-(4 if has_simd() else 2):]:row['passage']=gap
    return pd.DataFrame(rows)
def verify():
    DEST.mkdir(exist_ok=True)
    for name,chk,cols in [('interval',rational_checks,['one_error','permutation','sharpness']),('quadrature',verify_quadrature,['prob','mass','slope','n']),('evaluation',check_physics,['relative','passage'])]:
        v=chk()
        v.to_csv(DEST/(name+'.csv'),index=False)
        print(name,len(v),v[cols].max().to_dict(),flush=True)
if __name__=='__main__':verify()
