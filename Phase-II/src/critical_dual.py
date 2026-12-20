"""Critical lower bound by dual multipliers and analytic first derivatives.

A feasible command must obey each of three inequalities, even though each is
tested at its own admissible error direction. We take a positive combination to
cancel the conflicting gradients. The proposed multipliers have no force unless
the resulting interval inequality is strict across the entire rectangle.
"""
from threshold_negative import *

def extended():
    a=refined()
    _,h=raw()
    here=Path(__file__).resolve().parent
    rawp=lambda x:json.loads((here/x).read_text('utf-8'))
    arc=rawp('critical_points.json');assert len(arc)==79
    extra=rawp('threshold_points.json')
    a.make_sites(dict(h,pairs=np.vstack([h['pairs'],np.array(arc+extra,'i8')])))
    a.arc_start=len(h['pairs'])
    return a
from positive import TIP
from verify import store
Q=Fraction
LOW=['30','46.004842','58.362286','69.748571','80']
DIRECTIONS=[(191,47,225),(174,20,214),(173,14,208),(162,1,203)]
def shifted(base,d,q,phi):
    # derivatives with respect to d and q, expressed in radians
    u,b,f=base
    r=deg(q);v=plus(times(r.cos(),b),times(r.sin(),f))
    w=minus(times(r.cos(),f),times(r.sin(),b))
    h=deg('.1');p=deg(phi);a=deg(d)
    x=h.cos();y=h.sin()*p.cos();z=h.sin()*p.sin()
    A=x*a.cos()-y*a.sin()
    B=x*a.sin()+y*a.cos()
    ray=plus(times(A,u),plus(times(B,v),times(z,w)))
    rd=minus(times(A,v),times(B,u))
    rq=minus(times(B,w),times(z,v))
    return ray,rd,rq
def partial(v,s,c,a,da):
    return plus(times(s,cross(da,v)),times(1-c,plus(times(inner(v,da),a),times(inner(v,a),da))))
class Jet:
    def __init__(self,f,j):
        self.index=j;self.f=f;self.r=f.r;self.phi=DIRECTIONS[j]
        self.tip=self.r.lever(TIP);self.g0=f.lo-self.r.O[1];self.g1=f.hi-self.r.O[1]
        self.vel=cross(f.axis,minus(self.tip,f.E))
        self.grav=cross(f.axis,f.G)
        self.mat=f.r.material(len(f.r.upper)-4+j)
    def ray(self,x,which):
        return shifted(self.r.base,*x,self.phi[which])
    def reach(self,x):
        a,*W=self.ray(x,0)
        t=deg(60);s=t.sin();c=t.cos()
        v=self.tip
        first=cross(a,v)[1]
        if not (first>0 and cross(a,around(a,t)(v))[1]>0):return
        return (around(a,t)(v)[1]-self.g0,*[partial(v,s,c,a,w)[1] for w in W])
    def pose(self,x,i):
        a,*W=self.ray(x,i)
        v=self.tip
        goal=self.g1 if i==1 else self.g0
        b=v[1]-inner(a,v)*a[1];c=cross(a,v)[1]
        height=goal-v[1]
        discr=c*c-(2*b+height)*height
        if not (b<0 and c>0 and height>0 and discr>0):return
        t=2*(height/(c+discr.sqrt())).atan()
        # At fixed d,q this is the first increasing root, unique to 60°.
        R0=around(a,t);s=t.sin();ca=t.cos()
        rate=cross(a,R0(v))[1]
        if not rate>0:return
        T=[-partial(v,s,ca,a,w)[1]/rate for w in W]
        def deriv(y):
            pos=R0(y)
            return pos,*[plus(partial(y,s,ca,a,w),times(dt,cross(a,pos))) for w,dt in zip(W,T)]
        return deriv
    def torque(self,x):
        op=self.pose(x,1)
        if op is None:return
        A=op(self.vel);B=op(self.grav)
        s,p,q=[inner(v,self.f.F)+k[2] for v,k in zip(A,B)]
        if A[0][1]>0:return H(LIMIT)-s,-p,-q
        if A[0][1]<0:return H(LIMIT)+s,p,q
    def gap(self,x):
        op=self.pose(x,2)
        if op is None:return
        u,y=self.mat;v,p,q=op(u)
        w=minus(v,y)
        return squares(w)-self.f.distance2,2*inner(w,p),2*inner(w,q)
    def component(self,x,j):
        return (self.reach,self.torque,self.gap)[j](x)
    def verify(self,x,ids0):
        # Without uniqueness no tip-specific inequality is invoked.
        m=(x[0].mid(),x[1].mid())
        if self.index==0:
            # The search assigns a pair of material points and three legal
            # perturbation azimuths to the ENTIRE cell. Rounding here can only
            # affect the choice of proposals. Both value and derivative calls
            # below must use this same fixed assignment.
            k=min(78,max(0,round((float(m[0])-16)*20)))
            self.mat=self.r.material(self.r.arc_start+k)
            self.phi=(round(183+(k-40)/5),round(38+(k-40)/4),round(218+(k-40)*.175))
        rad=[deg(z-z.mid()) for z in x]
        rows=[]
        for j in (1,2,0):
            a=self.ray(x,j)[0]
            t,who=self.f.contact(a,self.f.hi if j==1 else self.f.lo,ids0)
            if t is None:return 1
            if who.size!=1 or who[0]!=TIP:continue
            w=self.component(x,j)
            if w is None:continue
            if w[0]<0:return 2+j
            anchor=self.component(m,j)
            if anchor is None:continue
            row=(anchor[0],w[1],w[2])
            # value-centred mean value form on a convex box
            if row[0]+row[1]*rad[0]+row[2]*rad[1]<0:return 5+j
            rows.append(row)
        if len(rows)<2:return 0
        def multipliers(u):
            # approximate arithmetic proposes strictly nonnegative rational weights.
            count=len(u)
            if not np.isfinite(u).all():return False
            if max(u)<=0 or min(u)<0:return False
            scale=10**10/max(u)
            p=[int(round(x*scale)) for x in u]
            z=sum(p[k]*rows[k][0] for k in range(count))
            return z+sum(rad[j]*sum(p[k]*rows[k][j+1] for k in range(count)) for j in range(2))<0
        A=np.array([[float(q.mid()) for q in r[1:]] for r in rows])
        if len(rows)==3:
            m0=np.cross(A[:,0],A[:,1])
            if multipliers(m0) or multipliers(-m0):return 9
        for i in range(len(rows)):
            for j in range(i):
                for h in (1,0):
                    w=np.zeros(len(rows))
                    w[i]=A[j,h];w[j]=-A[i,h]
                    if multipliers(w) or multipliers(-w):return 8
        return 0
def certificate(r,pts,i,j,depth=60,detail=False,threshold=16):
    t=perf_counter();a=max(Q(30),Q(LOW[i])-1);b=min(Q(80),Q(LOW[j])+1)
    f=Limit(r,pts,a,b,10,'1.025');f.F=weights(80,'1.025')
    jet=Jet(f,i) if j==i+1 else None
    stack=[(0,0,0,0,pts,pts,pts,pts)]
    area=0;n=0;count=0;maxdepth=0
    reason=Counter()
    @lru_cache(maxsize=8000)
    def interval(maximum,k,h):
        z=H(maximum)/(1<<k)
        return continuous(z*h,z*(h+1))
    while stack:
        g,ii,k,jj,l,h,u,v=stack.pop()
        d,q=interval('19.9',g,ii),interval('360',k,jj)
        n+=1;maxdepth=max(maxdepth,g+k)
        w=H('.1')
        why,l,h=f.test(specified(r.base,d+w,q),l,h)
        if not why:
            why,u,v=f.test(specified(r.base,d-w,q),u,v)
            why=-why
        if not why and jet is not None and g+k>=threshold:
            result=jet.verify((d,q),pts)
            if result:why=10+result
        if why:
            area+=1<<(depth-g-k)
            count+=1
            reason[int(why)]+=1
        else:
            if g+k>=depth or n>300000:raise ValueError(i,j,n,g,k,str(d),str(q),reason)
            a0=19.9/(1<<g)
            b0=360*max(.001,sin(radians(float(d.upper())+.1)))/(1<<k)
            if a0*1.15>=b0:
                for e in [1,0]:stack.append((g+1,2*ii+e,k,jj,l,h,u,v))
            else:
                for e in [1,0]:stack.append((g,ii,k+1,2*jj+e,l,h,u,v))
        if detail and n%25000==0:print(i,j,n,maxdepth,count,reason,round(perf_counter()-t,3),flush=True)
    assert area==1<<depth and 2*count==n+1
    row=dict(readings=[LOW[i],LOW[j]],size=[str(a),str(b)],mass=80,effort=LIMIT,precision=ctx.prec,
          nodes=n,terminal=count,depth=maxdepth,area='1',reasons=dict(reason),elapsed=perf_counter()-t)
    print(row,flush=True)
    return row
def run():
    assert LIMIT=='188.830'
    from itertools import combinations
    r=extended();p=r.subset(int(os.getenv('APEX_SUBSET','16')))
    if len(sys.argv)>1:
        for i in map(int,sys.argv[1:]):certificate(r,p,i,i+1,detail=True)
        return
    out=[certificate(r,p,i,j) for i,j in combinations(range(5),2)]
    store('critical_lower_'+str(ctx.prec),out)
    print('PASS. Four impossible at',LIMIT,flush=True)
if __name__=='__main__':run()
