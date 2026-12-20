"""Independent exclusion via a square grid covering a Cartesian disc of axes.
It contracts each possible contact time by an interval Newton step. No
analytic time-of-contact formula or precomputed search tree is used.
"""
from model import *
from collections import Counter
from time import perf_counter
def full_ends(t):
    return t.lower(),t.upper()
def rough(a):
    return float(a.mid())
def region(x):
    return H(str(x))
def fast_cube(ids,r):
    if len(ids)==1:return r.lever(int(ids[0]))
    v=r.vertices[ids]
    return plus(times(R(1)/1000000,box(v.min(0),v.max(0))),r.correction)
class Disk:
    def __init__(self,rig,points,lo,hi,gap,excess='1.025'):
        self.r=rig;self.points=points
        self.lo,self.hi=target(lo),target(hi)
        self.z=deg(60);self.g=H(gap)/1000
        self.stop=continuous(0,self.z)
        self.F=weights(hi,excess)
        self.G=rig.selfgravity(1)
        self.axis=rig.axes[1];self.E=minus(rig.J[1],rig.O)
        self.distance2=self.g**2
        self.notes=[str(z) for z in (lo,hi,gap,excess)]
        assert self.g>=0 and H(excess)>=1
        # Every potential contact site starts too far outboard.
        assert fast_cube(points,rig)[1]+rig.O[1]<self.hi<self.lo
    def contact(self,a,goal,ids):
        t=self.stop
        r=self.r
        c,d,e=None,None,None
        for trial in range(11):
            if len(ids)>1:
                direction=around(a,-t)(r.n)
                ix=support_candidates(r.vertices[ids],direction)
                if len(ix)<len(ids):
                    ids=ids[ix];c=None
            if c is None:
                v=fast_cube(ids,r)
                u=inner(v,a)*a[1]
                # world Y(t)=d+c*sin(t)+e*cos(t)
                c=cross(a,v)[1];d=u+r.O[1];e=v[1]-u
            u=t.mid()
            f=d+c*u.sin()+e*u.cos()
            slope=c*t.cos()-e*t.sin()
            if not slope.contains(0):
                proposed=u+(goal-f)/slope
                if not t.overlaps(proposed):return None,ids
                prev=t;t=t.intersection(proposed)
                if len(ids)==1 and trial>=2 and float(t.rad())>.99*float(prev.rad()):break
            else:
                if not (f+slope*(t-u)).overlaps(goal):return None,ids
                left=t.lower().union(u)
                if not (d+c*left.sin()+e*left.cos()).overlaps(goal):
                    t=u.union(t.upper())
                else:
                    right=u.union(t.upper())
                    if not (d+c*right.sin()+e*right.cos()).overlaps(goal):
                        t=t.lower().union(u)
                    else:break
        return t,ids
    def fused(self,a,t):
        # Find one pair of points closer than the permitted separation
        # at the required end configuration. The estimates only sort proposals.
        if self.g==0:return False
        T=around(a,t)
        x,y=self.r.hint
        M=np.stack([midpoint(T(i)) for i in BASIS])
        u=x@M-y
        s=np.einsum('ij,ij->i',u,u);j=int(s.argmin())
        if s[j]>rough(self.distance2)*1.0001:return False
        p,q=self.r.material(j)
        return squares(minus(T(p),q))<self.distance2
    def elbow(self,a,t,high):
        # Scalar torque via world coordinates of a unit virtual angular velocity.
        T=around(a,t)
        radius=minus(fast_cube(high,self.r),self.E)
        rate=T(cross(self.axis,radius))
        torque=inner(rate,self.F)+T(cross(self.axis,self.G))[2]
        return (torque<-189 and rate[1]<0) or (torque>189 and rate[1]>0)
    def test(self,a,low,high):
        # High load cost is a strong early filter.
        th,high=self.contact(a,self.hi,high)
        if th is None:return 1,None,None
        if self.elbow(a,th,high):return 2,None,None
        tl,low=self.contact(a,self.lo,low)
        if tl is None:return 3,None,None
        if self.fused(a,tl):return 4,None,None
        if self.fused(a,th):return 5,None,None
        return 0,low,high
    def search(self,cap=250000,depth=22,echo=0):
        t0=perf_counter();counts=Counter();bad=[];n=0;deep=0
        R2=deg(20).sin()**2
        @lru_cache(maxsize=4096)
        def coord(k,i):
            w=H('.7')/(1<<k)
            return (w*i-H('.35')).union(w*(i+1)-H('.35'))
        stack=[(0,0,0,self.points,self.points)]
        area=Fraction(0);leaf=0
        while stack:
            k,i,j,p,q=stack.pop()
            x,y=coord(k,i),coord(k,j)
            n+=1;deep=max(k,deep)
            if x*x+y*y>R2:why=6
            else:
                a=disk(self.r.base,x,y)
                why,p,q=self.test(a,p,q)
            if why:
                counts[why]+=1
                area+=Fraction(1,4**k);leaf+=1
            elif k==depth:
                bad.append([k,i,j,len(p),len(q)])
                if len(bad)>=4:break
            else:
                for o in [1,0]:
                    for z in [1,0]:stack.append((k+1,i*2+o,j*2+z,p,q))
            if echo and n%echo==0:print(n,k,i,j,len(stack),counts,round(perf_counter()-t0,2),flush=True)
            if n>cap:break
        if not stack and not bad:assert area==1 and 4*leaf==3*n+1
        causes=['split','heavy unavailable','elbow overload','small unavailable','small interference','heavy interference','outside disc']
        return dict(inputs=self.notes,points=len(self.points),prec=ctx.prec,nodes=n,leaves=leaf,reasons={causes[k]:v for k,v in counts.items()},
            unresolved=bad,pending=len(stack),area=str(area),depth=deep,seconds=perf_counter()-t0)
if __name__=='__main__':
    t0=perf_counter();r=Rig();p=r.subset()
    print('candidates',len(p),round(perf_counter()-t0,3),flush=True)
    for args in ([sys.argv[1:]] if len(sys.argv)>1 else [('30','80','0'),('30','75','10'),('67','80','10')]):
        print(Disk(r,p,*args).search(echo=5000),flush=True)
