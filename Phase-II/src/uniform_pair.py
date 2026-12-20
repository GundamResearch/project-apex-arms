"""CN3. A relaxed negative problem over all redistributions of two shafts.
Weight can be removed because its sign is adverse (both end transfers verified).
"""
from pair_intervals import *
from pair_certificates import reset
from copy import copy
PROOFS=CN/'transfer'
def witness_centres():
    # For the middle fragment, length affects the same reference point with
    # a constant local weight in [0,1]. For the hand, translation is rigid.
    u=wh.link_vectors(0)[2][1]
    centre=[];sides=[]
    for s in (-70,70):
        V,J,U,C,W=ref(s)
        arms=C[1:]-J[1]
        centre.append(arms)
        sides.append(tuple(cross(u,ip(x,'2e-8')) for x in arms))
    # Check conformity of the affine definition to 15 production geometries.
    err=0.
    for s in range(-70,71,10):
        V,J,U,C,W=ref(s)
        q=(s+70)/140
        err=max(float(abs(C[1:]-J[1]-((1-q)*centre[0]+q*centre[1])).max()),err)
    assert err<1e-13
    return centre,sum(sides,()),err
def angles_all(dlim,stop):
    values=(rad(dlim),2*A.pi(),rad(stop),A(140))
    starts=(A(0),A(0),A(0),A(-70))
    @lru_cache(maxsize=4096)
    def angle(j,z):
        l,i=z
        h=values[j]/(1<<l)
        return interval(starts[j]+i*h,starts[j]+(i+1)*h)
    def sizes(key):
        w=[float(values[j])/(1<<k) for j,(k,i) in enumerate(key)]
        w[1]*=min(1.,float(angle(0,key[0]).upper()))
        return w
    return angle,sizes
def split(stack,key,h,*state):
    k,j=key[h]
    for y in (1,0):
        child=key[:h]+((k+1,j*2+y),)+key[h+1:]
        stack.append((child,*state))
def gravity(dlim=20,stop=60):
    start=perf_counter()
    centre,dirs,err=witness_centres()
    box,width=angles_all(dlim,stop)
    stack=[(((0,0),)*3,)]
    trace=bytearray();volume=Fraction(0)
    peak=-1000.;depth=0
    while stack:
        key,=stack.pop()
        d,q,t=[box(j,z) for j,z in enumerate(key)]
        a=ball_axis(d,q);z=rot(a,-t)(Z)
        moments=[dot(h,z) for h in dirs]
        if all(x<0 for x in moments):
            h=3
            l=sum(r[0] for r in key)
            depth=max(depth,l);volume+=Fraction(1,1<<l)
            peak=max(peak,max(float(x.upper()) for x in moments))
        else:
            h=int(np.argmax(width(key)))
            assert key[h][0]<32
            split(stack,key,h)
        trace.append(h)
    assert volume==1 and peak<0
    return dict(time=perf_counter()-start,centres=np.array(centre).tolist(),nodes=len(trace),depth=depth,maximum=peak,
                length_error=err,gravity_margin='2e-8',delta=dlim,excursion=stop),bytes(trace)
class Allocation:
    def __init__(self,angle=60,elbow='189',mu='1',kg0=30,kg1=80,span=20,gamma=2,arbitrary=True):
        self.p=p=Pair(angle=angle,elbow=elbow,kg0=kg0,kg1=kg1,mu=mu,gamma=gamma)
        if arbitrary:p.small=-wh.radius(kg0)
        self.box,self.width=angles_all(span,angle)
        self.controls=dict(**p.params,span=span,small_presentation_free=arbitrary)
        p.tissue=(A(0),)*3
        a,b=wh.anatomy('basis')[0][:2]
        self.db=mul(1/(1000*wh.norm(b)),b)
        self.da=add(self.db,mul(-1/(1000*wh.norm(a)),a))
        for s in [-70,70]:
            assert p.o[1]+p.a[1]+s*self.da[1]+integer_hull(Y)<p.large<p.small
    @lru_cache(maxsize=16384)
    def view(self,d,q):
        a=ball_axis(self.box(0,d),self.box(1,q))
        r=rot(a,-self.p.stop)(Y)
        h=add(Y,mul(-a[1],a))
        top=self.p.o[1]+dot(self.p.a,r)+integer_hull(r)-self.p.small
        direct=dot(self.da,r)
        alph=dot(self.p.a,h)+integer_hull(h)
        return a,top,direct,alph,dot(self.da,h)
    @lru_cache(maxsize=8192)
    def move(self,u,i0):
        root=self.p;x=self.box(3,u)
        p=copy(root);p.a=add(root.a,mul(x,self.da));p.b=add(root.b,mul(x,self.db))
        return p
    def reduce(self,key,i,ts):
        d,q,s,x=key
        a,top,direct,alpha,step=self.view(d,q)
        shift=self.box(3,x)
        if not alpha+shift*step<0:return 'coarse',i,ts
        if top+shift*direct<0:return 'inward',i,ts
        p=self.move(x,None)
        t=self.box(2,s)
        if ts is not None:
            if not ts.overlaps(t):return 'range',i,ts
            t=ts.intersection(t)
        for k in range(8):
            j=exposed(i,rot(a,-t)(p.n))
            u=p.feasible(a,t,j)
            if u is None:return 'support',j,None
            done=(i==j);t,i=u,j
            if done:break
        M=rot(a,-t);y=M(Y)
        if not (p.o[1]+dot(p.a,y)+spread(i,y)).overlaps(p.large):return 'heavy',i,t
        c,z=p.torque(i,y,M(Z))
        if c<0 and z< -p.limit:return 'joint',i,t
        return 'ambiguous',i,t
    def prove(self,maxlevel=65,limit=600000,verbose=25000,check=None):
        start=perf_counter()
        stack=[(((0,0),)*4,None,None)]
        trace=bytearray();deep=0;miss=[];leaves=Counter();volume=Counter()
        while stack:
            key,i,t=stack.pop()
            status,i,t=self.reduce(key,i,t)
            level=sum(r[0] for r in key)
            if status in ('coarse','ambiguous'):
                width=self.width(key)
                width[2]=0. if status=='coarse' else min(width[2],2*float(t.rad()))*.33
                width[3]*=.003
                h=int(np.argmax(width))
                if level>=maxlevel or len(trace)>=limit:
                    miss.append((key,status));h=9
                else:split(stack,key,h,i,t)
            else:
                h=4+['inward','support','heavy','joint','range'].index(status)
                leaves[status]+=1
                volume[status]+=Fraction(1,1<<level)
                deep=max(deep,level)
            if check is not None:assert check[len(trace)]==h
            trace.append(h)
            if verbose and len(trace)%verbose==0:print(len(trace),key,round(perf_counter()-start,1),dict(leaves),flush=True)
            if len(miss)>=8:break
        if check is not None:assert bytes(trace)==check
        if not miss:
            assert not stack and sum(volume.values())==1 and len(trace)==2*sum(leaves.values())-1
        self.view.cache_clear();self.move.cache_clear()
        return dict(params=self.controls,prec=wh.ctx.prec,seconds=perf_counter()-start,nodes=len(trace),depth=deep,
                  leaves=dict(leaves),miss=miss,frontier=len(stack),volume={k:str(v) for k,v in volume.items()}),bytes(trace)
def main():
    r,_=gravity()
    print('gravity',r['maximum'],r['nodes'],flush=True)
    r,_=Allocation().prove()
    print(r,flush=True)
if __name__=='__main__':main()