"""CN2. Certify a continuum of payloads with two or three shoulder directions."""
from pair_positive import *
from collections import Counter
from itertools import combinations
from functools import lru_cache
import math
PANEL={20:('30','72.9'),6:('66.6','80'),8:('59','78.7'),4:('75.8','80')}
HERE=CN/'continuous_mass'
def minimum_grid(mass,d,detail=False):
    # Deliberately use the weaker free-squeeze test. Set both member
    # endpoints to that of the single load. The short-reach premise is unchanged.
    p=Pair(mass-1,mass)
    p.small=p.large
    queue=[(0,0)];tally=Counter();bad=[]
    while queue:
        k,j=queue.pop()
        t=interval(p.stop*j/(1<<k),p.stop*(j+1)/(1<<k))
        state,ids,ts,alpha=p.try_axis(rad(d),rad(320),ts=t)
        if state in ('alpha?','ambiguous'):
            if k>=9:
                bad.append([k,j,state])
                if not detail:break
            else:queue.extend([(k+1,j*2+1),(k+1,j*2)])
        else:tally[state]+=Fraction(1,1<<k)
    if not bad:assert sum(tally.values())==1
    return dict(kg=mass,tilt=d,excluded=int(not bad),exception=str(bad[:2]),**{k:str(tally[k]) for k in ('inward','joint','support','heavy')})
def lower():
    M=[30,74,80]
    grid=[minimum_grid(m,d,True) for d in ANGLES for m in M]
    y=pd.DataFrame(grid)
    incidence=1-y.pivot(index='tilt',columns='kg',values='excluded').to_numpy().astype(int)
    print('Not excluded for 30, 74, 80:\n',np.array(ANGLES),'\n',incidence.T,flush=True)
    cut=[]
    for a,b in combinations(range(11),2):
        omitted=np.flatnonzero(incidence[a]+incidence[b]==0)
        assert len(omitted)>0
        cut.append(dict(tilt_a=ANGLES[a],tilt_b=ANGLES[b],impossible=M[int(omitted[0])]))
    assert len(cut)==55
    return grid,cut
def ceiling(x):return int(x.upper().ceil().unique_fmpz())
def floor(x):return int(x.lower().floor().unique_fmpz())
class Axial:
    # Conservative integer boxes. Allow 2 micrometres of rounding on each
    # in-memory triangle coordinate of the axial source.
    def __init__(self):
        triangles=axis().v.reshape(-1,3,3)
        self.nt=int(len(triangles))
        self.xmin=np.array([2750000,0,-880000],dtype=np.int64)
        self.xmax=np.array([3150000,0,-400000],dtype=np.int64)
        self.rmax=400000
        lo=np.floor(1.e6*triangles.min(1)).astype('i8')-2
        hi=np.ceil(1.e6*triangles.max(1)).astype('i8')+2
        assert (hi>lo).all() and max(abs(lo).max(),abs(hi).max())<50000000
        keep=self.squared(lo,hi,self.xmin,self.xmax)<=(7*self.rmax)**2
        self.lo=lo[keep];self.hi=hi[keep]
    @staticmethod
    def squared(lo,hi,m,M):
        gap=np.maximum(0,np.maximum(m-hi,lo-M))
        assert gap.dtype=='i8' and np.max(gap)<60_000_000
        return ((gap*np.array([10,7,10],'i8'))**2).sum(1)
    def check(self,C,r):
        m=np.array([floor(x*10**6) for x in C])
        M=np.array([ceiling(x*10**6) for x in C])
        rr=ceiling(r*10**6)
        if not ((m>=self.xmin).all() and (M<=self.xmax).all() and rr<self.rmax):return -1
        gap2=int(self.squared(self.lo,self.hi,m,M).min())
        edge=min(7*self.rmax,math.isqrt(gap2))
        return (edge-7*rr)/1.e7
def bound_text(x):
    # arb.str rounds a wide interval to a short human description, often
    # crossing the feasibility boundary. Keep explicit outward decimal bounds.
    def decimal(v):
        a,b=divmod(abs(v),10**12)
        return ('-' if v<0 else '')+str(a)+'.'+str(b).zfill(12)
    return [decimal(floor(x*10**12)),decimal(ceiling(x*10**12))]
def column(v):return [bound_text(x) for x in v]
class Family:
    def __init__(self,d):
        self.p=p=Pair(squeeze='1.025')
        self.u=u=ball_axis(rad(d),rad(320))
        self.v=v=add(p.a,raw_point(points()[13278]))
        self.b=v[1]-dot(v,u)*u[1]
        self.c=cross(u,v)[1]
        assert self.c>0 and self.b<0
        self.bend=rad(2)
        self.co=1/(1+(val('.7')*self.bend.tan())**2).sqrt()
        g=cross(p.n,u)
        self.speed=dot(p.a,g)-integer_hull(neg(g))
        assert self.speed>0
        a,b,axes=wh.link_vectors()
        self.origins=(p.o,add(p.o,a),add(add(p.o,a),b))
        self.bases=(neg(u),axes[1],axes[2])
        self.D=vect(points()-points()[13278])
    def item(self,m,ax):
        p=self.p;u=self.u;v=self.v
        r=(m*3/(4*A.pi()*950*val('.49'))).root(3)
        w=-r*self.co-p.o[1]-v[1]
        H=self.c*self.c-(2*self.b+w)*w
        if not (H>0 and w>0):return 'root'
        t=2*(w/(self.c+H.sqrt())).atan()
        if not 0<t<p.stop:return 'range'
        R=rot(u,t);T=rot(u,-t)
        n=T(p.n)
        slack=self.D@integer(n)
        if not (slack[13278]==0 and (slack>=0).sum()==1):return 'tip'
        g=cross(n,u)
        speed=dot(p.a,g)-integer_hull(neg(g))
        if not speed>0:return 'progress'
        D=add(p.o,R(v))
        C=(D[0],A(0),D[2]-val('.49')*r*self.co*self.bend.tan())
        # The force direction is independent of mass.
        f0=(A(0),p.y/80,p.z/80)
        press=dot(f0,p.n)
        mu=wh.norm(add(f0,mul(-press,p.n)))/press
        assert mu<1 and press>0
        if not press*m<650:return 'pressure'
        F=mul(m,f0)
        angles=[]
        for j in range(3):
            base=self.origins[j]
            L=cross(R(add(add(p.o,v),neg(base))),F)
            for h in range(j,3):
                L=add(L,mul(p.weight[h]*p.G,cross(R(add(p.com[h],neg(base))),Z)))
            if j==0:
                norm=wh.norm(L)
                if not norm<360:return 'resultant'
            moment=dot(L,R(self.bases[j]))
            if not abs(moment)<(360,189,54)[j]:return ('shoulder','elbow','wrist')[j]
            angles.append(moment)
        clearance=ax.check(C,r)
        if clearance<=.0001:return 'axial'
        if not (C[0]-.7*r>1.2 and C[0]+.7*r<3.65 and C[2]-.7*r> -val(HIPS)+val('.04') and C[2]+.7*r< -val('.12')):return 'target'
        h=hull('narrow')
        corners=np.array([[float(z.lower())-1e-9,float(z.upper())+1e-9] for z in C])
        # Ancillary FP64 estimated torso on every box with a single separating half-space.
        b=h[:,:3]
        low=(np.where(b>0,corners[:,0],corners[:,1])*b).sum(1)+h[:,3]
        gap=float((low-np.linalg.norm(b*[.7,1.,.7],axis=1)*(float(r.upper())+1e-9)).max())
        if not gap>.04001:return 'thorax'
        return dict(kg=bound_text(m),deg=bound_text(t*180/A.pi()),r=bound_text(r),C=column(C),pressure=bound_text(press*m),mu=bound_text(mu),
           speed=bound_text(speed),initial=bound_text(self.speed),torque=column(angles),resultant=bound_text(norm),
           min_tip_other=int(np.partition(slack,-2)[-2]),axial=clearance,throat=gap)
def continuous(d,ax):
    s0,s1=PANEL[d]
    f=Family(d);start=perf_counter()
    stack=[(0,0)];cover=[];failed=Counter()
    mass0=val(s0);span=val(s1)-mass0
    while stack:
        k,j=stack.pop()
        m=interval(mass0+span*j/(1<<k),mass0+span*(j+1)/(1<<k))
        y=f.item(m,ax)
        if type(y)==str:
            if k>=20:raise ArithmeticError((d,k,j,m,y))
            stack.extend([(k+1,j*2+1),(k+1,j*2)])
            failed[y]+=1
        else:cover.append(dict(depth=k,cell=j,**y))
    assert sum(Fraction(1,1<<r['depth']) for r in cover)==1
    data=dict(tilt=d,phi=320,kg_low=s0,kg_high=s1,nodes=2*len(cover)-1,leaves=len(cover),depth=max(r['depth'] for r in cover),
             torque_bound=max(abs(float(x)) for r in cover for x in r['torque'][1]),
             minimum_gap=min(r['axial'] for r in cover),throat=min(r['throat'] for r in cover),seconds=perf_counter()-start)
    for r in cover:
        assert float(r['deg'][1])<60 and float(r['resultant'][1])<360
        assert float(r['pressure'][1])<650 and float(r['mu'][1])<1
        assert float(r['speed'][0])>0 and float(r['initial'][0])>0
        for a,t in zip(r['torque'],TO):assert max(abs(float(x)) for x in a)<t
    return data,dict(splits=dict(failed),cover=cover)
def review_motion(d):
    # A single over-cover extends past the largest accepted angle in each family.
    b=build_parcel(100,0)
    a=turnvector(d,320.)
    V,J,U,C,W=ref()
    r=float(wh.radius(80).upper())+1e-8
    t=np.deg2rad(60.)
    def hi(v,s):return float((projection(v-J[0],a,s,0,t)+J[0]@s).max())
    y=[-hi(v,EY) for v in V]
    x=[-hi(v,-np.array([1.,0.,0.])) for v in V]
    assert min(y[:2])>r+.0001 and min(y)>.10 and min(x)>.52
    own=max(float((W[k:]*np.linalg.norm(C[k:]-J[k],axis=1)).sum()*G0) for k in range(3))
    assert own<min(TO)
    return dict(y=y,x=x,maximum_r=r,free_moment=own,
         sweeps=[sweep(b,a,60.,0.,j,m) for j,m in product(range(3),[False,True])])
def run():
    HERE.mkdir(exist_ok=True,parents=True)
    t=perf_counter()
    g,c=lower()
    dump(HERE/'grid_lower.csv',g);dump(HERE/'counterpairs.csv',c)
    ax=Axial()
    print('axial',ax.nt,len(ax.lo),flush=True)
    rows=[]
    with Meter(.4) as log:
        fixed=set_fixed(build_parcel(100,0),SAFE)
        assert not any(fixed)
        for d in PANEL:
            log.active='stationary'+str(d)
            r,u=continuous(d,ax)
            print(r,flush=True)
            log.active='swept'+str(d)
            h=review_motion(d)
            put(HERE/(str(d)+'.json'),dict(parameters=r,fixed=fixed,motion=h,**u))
            rows.append(dict(**r,triangles=ax.nt,swept_cells=sum(len(w['trace']) for w in h['sweeps']),
                  cpu=sum(w['cpu_cases'] for w in h['sweeps'])))
    dump(HERE/'regions.csv',rows)
    put(HERE/'run.json',dict(seconds=perf_counter()-t,meta=rows,kept=len(ax.lo),statistics=log.stats(),precision=wh.ctx.prec))
if __name__=='__main__':run()