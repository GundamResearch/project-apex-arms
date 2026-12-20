"""CP3. Bernstein coefficients and quadratic certificates on all axes of a cap."""
import numpy as np
import math
from pathlib import Path
from arm_bound import A,anatomy,norm,dot,cross,mul,add,val,rad,rot,ctx
from fractions import Fraction as F
from functools import lru_cache
from io_apex import ROOT,OUT,INPUT,put,get,sha,dump
from scipy.optimize import minimize_scalar
from time import perf_counter
from itertools import product
import sys
TRANS=OUT/'object/allocation/axis_choice/experience/projection'
Y=(0,1,0)
def init(bits):
    ctx.prec=bits;fixed.cache_clear();trig.cache_clear()
@lru_cache(None)
def fixed():
    seg,axes=anatomy('basis')
    p,q=seg[:2];a=mul(-1,axes[0]);z=add((0,0,1),mul(-a[2],a))
    b=mul(1/norm(z),z);c=cross(a,b)
    assert abs(norm(a)-1)<A('1e-27') and abs(norm(b)-1)<A('1e-27')
    return p,q,axes[1],a,b,c,norm(p),norm(q)
def interval(x,y):
    m=(x+y)/2;r=(y-x)/2
    return rad(m)+A(0,rad(r).upper())
def vectors(pair,e,unit):
    p,r,elbow,_,_,_,P,Q=pair
    q=rot(elbow,e)(r)
    v=add(p,q);w=add(mul(1/Q,q),mul(-1/P,p))
    if unit:
        k=dot(p,q)
        a=P*P+Q*Q+2*k;b=2-2*k/(P*Q)
        if not (a>0 and b>0):return None
        return mul(1/a.sqrt(),v),mul(1/b.sqrt(),w)
    return mul(A(1)/2,v),mul(A(7)/50,w)
def mode(vw,signs):
    v,w=vw;return add(mul(signs[0],v),mul(signs[1],w))
@lru_cache(None)
def trig(t):return (rad(t)/2).tan()
def abc(u,I,J,m):
    i=trig(I);j=trig(J)
    k=i*j
    C=(1-k)*u[1]-(1+k)*val(m)
    L=mul(i+j,cross(u,Y))
    Q=[[k*(u[r]*Y[c]+u[c]*Y[r]) for c in range(3)] for r in range(3)]
    return Q,L,C
def floatv(u):return np.array([float(a.mid()) for a in u])
def choose(coeff):
    # This entire search is disposable. Only the two selected decimals enter the certificate.
    _,_,_,A0,B0,C0,_,_=fixed();a,b,c=map(floatv,(A0,B0,C0))
    Q,L,K=coeff
    M=np.stack([floatv(w) for w in Q]);s=floatv(L);k=float(K.mid())
    if not np.any(s) and not np.any(M):return [str(k/2.),'0']
    t=math.radians(20);co=math.cos(t);si=math.sin(t)
    centre=co*a
    def at(angle):return centre+si*(math.cos(angle)*b+math.sin(angle)*c)
    def value(az):
        q=at(az)
        return (M@q+s)@q
    ang=np.arange(24)*np.pi/12.
    start=min(ang,key=value)
    opt=minimize_scalar(value,bounds=(start-.35,start+.35),method='bounded',options=dict(xatol=1.e-12))
    h=at(opt.x)
    lam=float(-((h-centre)@(2*M@h+s))/(2.*si*si))
    nu=float(a@(2.*(M@h+lam*h)+s))
    return [str(lam),str(max(0.,nu))]
def lower(coeff,parameters):
    Q,L,C=coeff;origin=fixed()[3]
    lam,nu=map(val,parameters)
    assert nu>=0
    # LDLᵀ test. The fourth pivot supplies a lower bound even without
    # normalizing the homogeneous quadratic form.
    u=[(p-nu*h)/2 for p,h in zip(L,origin)]
    R=[[(q+lam if i==j else q) for j,q in enumerate(row)]+[u[i]] for i,row in enumerate(Q)]
    R.append(u+[C-lam+nu*rad(20).cos()])
    for i in range(4):
        d=R[i][i]
        if not d>0:return None
        for j in range(i+1,4):
            f=R[j][i]/d
            for k in range(j,4):
                R[j][k]-=f*R[i][k]
                R[k][j]=R[j][k]
    return d
def sign_pair(label):
    if label=='exchange':return [(1,1),(-1,1)]
    if label=='scale':return [(-1,-1),(-1,1)]
    if label=='backward':return [(-1,0)]
    if label=='inward':return [(0,1)]
    raise KeyError(label)
def polynomials(vw,spec):
    a,b=spec['shoulder']
    for sign in sign_pair(spec['winner']):
        u=mode(vw,sign)
        for i,j in ((a,a),(a,b),(b,b)):yield abc(u,i,j,spec['margin'])
def bound(spec,limit=16000):
    lo,hi=map(F,spec['elbow']);pending=[(lo,hi)]
    cells=[];attempts=0;positive=[]
    while pending:
        a,b=pending.pop();attempts+=1
        if attempts>limit:raise RuntimeError(('budget',spec,a,b))
        vw=vectors(fixed(),interval(a,b),spec['unit']);ok=vw is not None
        vals=[];eps=[]
        if ok:
            for coeff in polynomials(vw,spec):
                w=choose(coeff)
                d=lower(coeff,w)
                if d is None:ok=False;break
                vals.append(w);eps.append(float(d.lower()))
        if ok:
            cells.append([str(a),str(b),vals]);positive+=eps
        else:
            if a==b or b-a<F(1,10**15):
                raise ArithmeticError(('unresolved',spec,a,b,w,len(vals)))
            mid=(a+b)/2;pending.extend([(mid,b),(a,mid)])
    return dict(spec=spec,cells=cells,minimum=min(positive),count=attempts,completed=len(cells))
def replay(record):
    spec=record['spec']
    a,b=map(F,spec['elbow'])
    tests=0
    for l0,h0,w in record['cells']:
        l,h=F(l0),F(h0);assert a==l and a<=h<=b
        vw=vectors(fixed(),interval(l,h),spec['unit'])
        for j,pair in zip(polynomials(vw,spec),w,strict=True):
            assert lower(j,pair)>0
            tests+=1
        a=h
    assert a==b and tests>0
    return tests
def witness(spec,axis):
    # At the rim. A single azimuth, either an endpoint or an interval in shoulder excursion.
    t=rad(axis);e=rad(20)
    _,_,_,a,b,c,_,_=fixed()
    u=add(mul(e.cos(),a),mul(e.sin(),add(mul(t.cos(),b),mul(t.sin(),c))))
    assert abs(norm(u)-1)<val('1e-27') and abs(dot(u,a)-e.cos())<val('1e-27')
    v,w=vw=vectors(fixed(),interval(*map(F,spec['elbow'])),spec['unit'])
    eps=[]
    for Q,L,C in polynomials(vw,spec):
        z=dot(u,[dot(u,k) for k in Q])+dot(L,u)+C
        assert z>0,(spec,z)
        eps.append(float(z.lower()))
    y=[[str(rot(u,rad(t))(r)[1]) for r in (v,w)] for t in spec['shoulder']]
    return dict(spec=spec,az=axis,minimum=min(eps),values=y)
def case(label,unit,winner,T,U,e='0',start='0',margin='0'):
    return dict(label=label,unit=bool(unit),winner=winner,shoulder=[str(T),str(U)],elbow=[str(start),str(e)],margin=str(margin))
def verify0():
    init(144)
    for unit,early,late in [(True,'6.89682','24.31048'),(False,'6.94196','24.45043')]:
        for winner,s,t in [('scale',0,early),('exchange',late,72)]:
            z=bound(case('smoke',unit,winner,s,t))
            print(s,t,z['minimum'])
    print(bound(case('elbow',True,'exchange','55',72,'67.5'))['completed'])
if __name__=='__main__':verify0()
