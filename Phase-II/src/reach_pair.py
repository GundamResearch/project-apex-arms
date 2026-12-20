"""CN1. Enclose all single-axis solutions for two task masses.
All definitive inequalities use real balls or bounded signed integer arithmetic.
The fast FP64 operations select a pivot or split. They never dismiss a solution.
"""
from rotation_menu import *
from steer_arm import ball_axis
from whole_hand import A,dot,rad,mul,cross,add,val,rot,integer_hull,raw_point,Fraction
from collections import Counter
import zlib
Y=(A(0),A(1),A(0))
Z=(A(0),A(0),A(1))
S=10**9
SC=wh.U0*S
D0=CN/'certificates'
def interval(a,b):
    return a.union(b)
def neg(v):return tuple(-t for t in v)
def fl(v):return np.array([float(x.mid()) for x in v])
def integer(d):
    hi=[int((x*S).upper().ceil().unique_fmpz()) for x in d]
    lo=[int((x*S).lower().floor().unique_fmpz()) for x in d]
    assert max(map(abs,lo+hi))*6*wh.U0<2**62
    return np.array(hi+lo,'i8')
def vect(z):
    assert z.dtype=='i8' and abs(z).max()<wh.U0
    return np.ascontiguousarray(np.hstack([np.maximum(z,0),np.minimum(z,0)]))
@lru_cache
def points():return wh.raw_integer('RightHand')-wh.coordinate()[3]
@lru_cache(maxsize=256)
def cloud(i):
    y=points() if i is None else points()[np.array(i)]
    m=vect(y)
    return y,m
def exposed(i,v):
    if i is not None and len(i)<=1:return i
    x,_=cloud(i)
    k=(x@fl(v)).argmax()
    z=vect(x-x[k])@integer(v)
    j=np.flatnonzero(z>=0)
    assert len(j) and k in j
    return tuple(int(h) for h in j) if i is None else tuple(i[h] for h in j)
def spread(i,v):
    x,m=cloud(i)
    if len(x)==1:return dot(raw_point(x[0]),v)
    c=integer(v)
    return interval(A(int((m@np.roll(c,3)).min()))/SC,A(int((m@c).max()))/SC)
def ip(v,err=0):
    # Physical parameters specified by decimals around the archived rigid bodies.
    return tuple(val(str(round(float(k),12)))+A(0,1)*val(err) for k in v)
class Pair:
    def __init__(self,kg0=40,kg1=80,angle=60,shift=0,mu='1',gamma=2,elbow='189',squeeze='1'):
        self.params=dict(kg0=kg0,kg1=kg1,angle=angle,shift=shift,mu=mu,gamma=gamma,elbow=elbow,squeeze=squeeze)
        p,q,u=wh.link_vectors(transfer=shift)
        _,eps,O,_=wh.coordinate()
        self.o=O
        self.b=add(q,neg(eps))
        self.a=add(p,self.b)
        self.e=u[1]
        self.stop=rad(angle)
        assert self.stop>0 and self.stop<A.pi()/2 and kg0<kg1
        V,J,U,C,W=ref(shift)
        # Reconstructed COM and mass coefficients are parameters in this proof.
        # Allow a 10 nm / 10 microgram box about each stored value.
        self.weight=ip(W,'1e-8')
        self.com=[ip(x,'1e-8') for x in C]
        self.G=val('9.80665')
        L=add(O,p)
        self.tissue=(A(0),)*3
        for j in [1,2]:
            self.tissue=add(self.tissue,mul(self.G*self.weight[j],cross(self.e,add(self.com[j],neg(L)))))
        assert abs(fl(self.a)-(J[2]-J[0])).max()<1e-12
        assert np.max(abs(fl(self.a)+points()/1.e6+fl(O)-V[2]))<1e-12
        assert abs(fl(self.e)-U[1]).max()<1e-12
        assert max(abs(fl(self.weight)-W))<1e-11
        assert max(abs(np.stack(list(map(fl,self.com)))-C).flat)<1e-11
        th=rad(gamma);s,c=th.sin(),th.cos()
        self.n=(A(0),c,-s)
        self.limit=val(elbow)
        self.z=self.G*kg1/2
        f=val(mu);assert f*c-s>0 and s>=0 and c>0 and val(squeeze)>=1
        self.y=self.z*(c+f*s)/(f*c-s)*val(squeeze)
        self.small=-wh.radius(kg0)/(1+(val('.70')*th.tan())**2).sqrt()
        self.large=-wh.radius(kg1)/(1+(val('.70')*th.tan())**2).sqrt()
        assert self.o[1]+self.a[1]+integer_hull(Y)<self.large<self.small
    def feasible(self,a,t,i):
        # For support point x, v = a_base + x and A = spin axis,
        # y(t)-y(0)=-b(1-cos t)+c sin t ; b<0.
        # w = y_required-y(0)>0. The unique rising root has
        # tan(t/2) = w / (c + sqrt(c*c - (2*b+w)*w)).
        h=add(Y,mul(-a[1],a));g=cross(Y,a)
        b=dot(self.a,h)+spread(i,h)
        c=dot(self.a,g)+spread(i,g)
        w=self.large-self.o[1]-self.a[1]-spread(i,Y)
        assert w>0
        D=c*c-(2*b+w)*w
        if D<0:return None
        if not D>0:return t
        den=c+D.sqrt()
        if den<0:return None
        if not den>0:return t
        r=2*(w/den).atan()
        return r.intersection(t) if r.overlaps(t) else None
    def torque(self,i,ry,rz):
        d=cross(ry,self.e)
        slope=dot(self.b,d)+spread(i,d)
        g=cross(add(mul(self.y,ry),mul(self.z,rz)),self.e)
        t=dot(self.b,g)+1024*spread(i,mul(A(1)/1024,g))+dot(self.tissue,rz)
        return slope,t
    def try_axis(self,d,q,i=None,ts=None,alpha=False):
        a=ball_axis(d,q)
        if not alpha:
            h=add(Y,mul(-a[1],a))
            alpha=dot(self.a,h)+integer_hull(h)<0
            if not alpha:return 'alpha?',i,ts,False
        # If b<0 and c>=0, y is increasing on [0,pi/2]. If c<0,
        # y is convex on that interval. The maximum is at an endpoint.
        r=rot(a,-self.stop)(Y)
        top=self.o[1]+dot(self.a,r)+integer_hull(r)
        if top<self.small:return 'inward',i,ts,alpha
        t=interval(A(0),self.stop) if ts is None else ts
        for _ in range(7):
            j=exposed(i,rot(a,-t)(self.n))
            u=self.feasible(a,t,j)
            if u is None:return 'support',j,None,alpha
            done=(i==j)
            t,i=u,j
            if done:break
        R=rot(a,-t);ry=R(Y)
        reach=self.o[1]+dot(self.a,ry)+spread(i,ry)
        if not reach.overlaps(self.large):return 'heavy',i,t,alpha
        slope,tau=self.torque(i,ry,R(Z))
        if slope<0 and tau< -self.limit:return 'joint',i,t,alpha
        return 'ambiguous',i,t,alpha
def prove(pair,plane=False,span=20,azimuth=320,cap=300000,maxlevel=64,check=None,verbose=0):
    deg=rad(span);q=rad(azimuth);twopi=A.pi()*2
    @lru_cache(maxsize=8192)
    def angle(j,k,z):
        start,wide=[(-deg if plane else A(0),2*deg if plane else deg),(q if plane else A(0),A(0) if plane else twopi),(A(0),pair.stop)][j]
        return interval(start+wide*z/(1<<k),start+wide*(z+1)/(1<<k))
    total=np.array([float(deg)*(1+int(plane)),0. if plane else 2*np.pi,float(pair.stop)])
    log=bytearray();leaves=Counter();measure=Counter();deep=0;bad=[];start=perf_counter()
    stack=[(((0,0),(0,0),(0,0)),None,None,False)]
    while stack:
        key,i,ts,alpha=stack.pop()
        d,q0,t0=(angle(j,*r) for j,r in enumerate(key))
        if ts is not None and not t0.overlaps(ts):
            state='range'
        else:
            ts=t0 if ts is None else ts.intersection(t0)
            state,i,ts,alpha=pair.try_axis(d,q0,i,ts,alpha)
        level=sum(j[0] for j in key)
        if state in ('alpha?','ambiguous'):
            width=total/[2.**k for k,z in key];width[1]*=min(1.,abs(float(d.upper())))
            width[2]=min(width[2],2*float(ts.rad()))*.33 if alpha else 0.
            decision=int(np.argmax(width))
            if level>=maxlevel or len(log)>=cap:
                decision=9;bad.append((key,len(i or []),str(ts),state))
            else:
                k,z=key[decision]
                for m in [1,0]:
                    child=key[:decision]+((k+1,2*z+m),)+key[decision+1:]
                    stack.append((child,i,ts,alpha))
        else:decision=['inward','support','heavy','joint','range'].index(state)+3
        if decision>2:
            measure[state]+=Fraction(1,1<<level)
            leaves[state]+=1
            deep=max(deep,level)
        if check is not None:assert check[len(log)]==decision
        log.append(decision)
        if verbose and len(log)%verbose==0:
            print('nodes',len(log),'leaves',dict(leaves),'depth',deep,'key',key,'sec',round(perf_counter()-start,2),flush=True)
        if len(bad)>=10:break
    if check is not None:assert len(check)==len(log)
    if not bad:
        assert sum(measure.values())==1 and len(log)==sum(leaves.values())*2-1
    return dict(seconds=perf_counter()-start,controls=pair.params,plane=plane,span=span,azimuth=azimuth,prec=wh.ctx.prec,
           nodes=len(log),leaves=dict(leaves),depth=deep,rectangular_measure={k:str(x) for k,x in measure.items()},
           pending=len(stack),unresolved=bad,mass=[str(x) for x in pair.weight],com=[[str(x) for x in a] for a in pair.com]),bytes(log)
if __name__=='__main__':
    for i in [True,False]:
        r,j=prove(Pair(),plane=i,verbose=5000)
        print({k:r[k] for k in ('seconds','nodes','leaves','depth','unresolved')},flush=True)