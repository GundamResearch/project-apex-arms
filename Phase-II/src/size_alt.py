"""CR2. Quasistatic ramp at every size x mass. The horizontal
component is identical across all m, the stand unloads proportionally."""
from cap_positive import *
from io_apex import dump
from multiprocessing import get_context
BASE=BASE.parent/'size'
BASE=BASE/'decimal'
TESTS={
 'A':('18.9','314',30,44), 'B':('13.65','319.5',41,'54.8'),
 'C':('10.15','325','51.8','64.3'), 'D':('7.65','327','61.3','72.9'),
 'E':('5.75','337.5','69.9',80),
 'F':('12.65','321.5',44,57),'G':('8.55','325',57,70),'H':('12.55','321.5',44,'57.4'),'I':('8.55','325','57.4','69.9')}
def trim(d,q,lo):
    # dY/dt = C cos(t) - B sin(t), positive through [0,60] since C>0 and B<0.
    a=Alternate(d,q)
    u,v,w=cg.axis(0,0),cg.axis(90,q),cg.cross(cg.axis(0,0),cg.axis(90,q))
    goal=-wh.radius(lo)*a.co
    def after(x,y,tt):
        t=rad(d)+interval_of(x)*A.pi()/180
        s=interval_of(y)*A.pi()/180
        r=add(mul(s.cos(),add(mul(t.cos(),u),mul(t.sin(),v))),mul(s.sin(),w))
        B=a.v[1]-dot(a.v,r)*r[1]
        C=cross(r,a.v)[1]
        if not (B<0 and C>0):return False
        return a.p.o[1]+rot(r,rad(tt[0]))(a.v)[1]>goal
    return after
class Worst(Alternate):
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
        # The entire triangular envelope combines the origin and two forces.
        total=(A(0),p.y,p.z);light=(A(0),p.y,p.z*3/8)
        press=dot(light,p.n)
        assert 0<dot(total,p.n)<press<650 and abs(p.z-val('392.266'))<val('1e-22')
        mu=wh.norm(add(total,mul(-dot(total,p.n),p.n)))/dot(total,p.n)
        for F0 in [total,light]:
            s=dot(F0,p.n)
            assert s>0 and wh.norm(add(F0,mul(-s,p.n)))<s
        angles=[];hmax=[]
        for j in range(3):
            base=self.origins[j]
            grav=(A(0),)*3
            for h in range(j,3):
                grav=add(grav,mul(p.weight[h]*p.G,cross(R(add(p.com[h],neg(base))),Z)))
            lever=R(add(add(p.o,v),neg(base)));spin=R(self.bases[j])
            moments=[]
            for F0 in [total,light,(A(0),)*3]:
                L=add(grav,cross(lever,F0))
                if j==0:
                    nh=wh.norm(L)
                    if not nh<360:return 'resultant'
                    hmax.append(nh)
                moment=dot(L,spin)
                if j==1 and not abs(moment)<val('188.674'):
                    # Virtual-work identity in the local frame avoids cancellations.
                    a0=cross(self.bases[j],add(add(p.o,v),neg(base)))
                    Y=lambda rt: dot(F0,rt(a0))+rt(p.tissue)[2]
                    moment=Y(R)
                    if not abs(moment)<val('188.674'):
                        def at(kg):
                            ga=(kg*3/(4*A.pi()*950*val('.49'))).root(3)
                            wa=-ga*self.co-p.o[1]-v[1]
                            ta=2*(wa/(self.c+(self.c**2-(2*self.b+wa)*wa).sqrt())).atan()
                            return Y(rot(u,ta))
                        deriv=dot(F0,R(cross(u,a0)))+R(cross(u,p.tissue))[2]
                        # At a fixed axis, theta is monotone as a function of size.
                        if abs(deriv)>0:
                            aa,bb=at(m.lower()),at(m.upper())
                            if abs(aa)<val('188.674') and abs(bb)<val('188.674'):
                                moment=max((aa,bb),key=lambda z:float(abs(z).upper()))
                if not abs(moment)<(360,val('188.674'),54)[j]:return ('shoulder','elbow','wrist')[j]
                moments.append(moment)
            angles.append(max(moments,key=lambda x:float(abs(x).upper())))
        norm=max(hmax,key=lambda x:float(x.upper()))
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
        return dict(kg=bound_text(m),deg=bound_text(t*180/A.pi()),r=bound_text(r),C=column(C),pressure=bound_text(press),mu=bound_text(mu),
           speed=bound_text(speed),initial=bound_text(self.speed),torque=column(angles),resultant=bound_text(norm),
           min_tip_other=int(np.partition(slack,-2)[-2]),axial=clearance,throat=gap)
def covering(n,d,q,h,lo,hi,force,ax,maxcount=220000,load_fraction=F(1)):
    u,v,w=cg.axis(0,0),cg.axis(90,q),cg.cross(cg.axis(0,0),cg.axis(90,q))
    a=Worst(d,q,force)
    assert load_fraction==1
    @lru_cache(maxsize=30000)
    def axisbox(x,y):
        t=rad(d)+interval_of(x)*A.pi()/180
        s=interval_of(y)*A.pi()/180
        rot=add(mul(t.cos(),u),mul(t.sin(),v))
        a.u=r=add(mul(s.cos(),rot),mul(s.sin(),w))
        b=a.v[1]-dot(a.v,r)*r[1]
        c=cross(r,a.v)[1]
        g=cross(a.p.n,r)
        speed=dot(a.p.a,g)-integer_hull(neg(g))
        assert speed>0 and b<0 and c>0
        return r,b,c,speed
    t0=perf_counter()
    size=hi-lo;total=0;leaves=active=outside=0;deep=0
    maxT=F(0);maxE=maxP=0;minX=minB=1.;ostep=0
    counts=Counter();depths=Counter()
    stack=[(0,((-h,h),(-h,h),(lo,hi)))]
    while stack:
        k,p=stack.pop()
        deep=max(k,deep)
        active+=1
        x,y,m=p
        if k>2 and not_needed(p,h):
            outside+=1;total+=F(1,1<<k)
            continue
        a.u,a.b,a.c,a.speed=axisbox(x,y)
        a.bases=(neg(a.u),*a.bases[1:])
        record=a.item(interval_of(m),ax)
        if isinstance(record,str):
            counts[record]+=1
            if k>=51 or active>maxcount:
                return dict(active=active,complete=False,k=k,cell=str(p),reason=record,causes=dict(counts))
            weights=[(b-c)*v for (c,b),v in zip(p,[20,20,1])]
            j=weights.index(max(weights))
            stack.extend((k+1,z) for z in split(p,j))
            continue
        t=bound_target(record,MOVE,ax)
        minX=min(minX,t['axial']);minB=min(minB,t['narrow'])
        maxP=max(maxP,float(record['pressure'][1]))
        maxE=max(maxE,*[abs(float(z)) for z in record['torque'][1]])
        maxT=max(maxT,F(record['deg'][1]))
        depths[k]+=1;total+=F(1,1<<k);leaves+=1
    assert total==1 and leaves+outside==1+sum(counts.values()) and 2*(leaves+outside)==active+1
    return dict(active=active,complete=True,leaves=leaves,discarded=outside,depth=deep,causes=dict(counts),
                angles=axisbox.cache_info().currsize,depths=dict(depths),swept_to=str(maxT),
                max_elbow=maxE,max_pressure=maxP,min_axial=minX,min_body=minB,seconds=perf_counter()-t0)
def check(name,d,q,h,lo,hi,gap=10,force='1.025',mode='all',bits=192,load_fraction=F(1)):
    now=perf_counter()
    d,q,h,lo,hi,gap=map(exact,(d,q,h,lo,hi,gap))
    assert 0<=d and 0<h<2 and d+h<=20 and 30<=lo<hi<=80
    clear(bits)
    goal=gap*10**6;assert goal.denominator==1
    g=int(goal);ax=axial_data()
    key=BASE/f'{name}_{bits}.json'
    checks=dict(elbow='188.674',masses=[30,80],ramp=True,name=name,half_deg=str(h),d=str(d),q=str(q),kmin=str(lo),kmax=str(hi),move=MOVE,
                gap_nm=g,force=force,precision=bits)
    assert (load_fraction==1) != name.startswith('partial_')
    if load_fraction!=1:checks['partial']=str(load_fraction)
    if key.exists():
        old=get(key)
        assert all(old[k]==v for k,v in checks.items())
        print(name,'already covered')
        return old
    cv=covering(name,d,q,h,lo,hi,force,ax,load_fraction=load_fraction)
    print(name,cv,flush=True)
    checks['positive']=cv
    if not cv['complete'] or mode=='force':return checks
    stop,stats=stop_bound(d,q,h,lo,F(1,1000))
    checks.update(angle=stats,stop=str(stop))
    reports=[]
    for left in (True,False):
        import size_sweep
        r=size_sweep.sweep(meshdata(),left,d,q,h,stop,MOVE,g,levels=32,cap=34,after=trim(d,q,lo))
        reports.append(r)
        print(name,r,flush=True)
        if not r['complete']:return dict(**checks,spacing=reports)
    checks['spacing']=reports
    if mode=='noaxial':return checks
    V,J,U,C,W=ref()
    a=turnvector(float(d),float(q));offset=np.array(MOVE)*1e-9
    # For any arc angle <=60°, a change of axis by h moves each point by at
    # most 2 sin(t/2) |a-a0| radius <= rad(h) radius. Verify radius numerically.
    rmax=max(np.linalg.norm(x-J[0],axis=1).max() for x in V)
    assert rmax<1.19999
    margin=1.2*np.deg2rad(float(h))+1.e-6
    def maximum(v0,s):return float((projection(v0-J[0],a,s,0.,np.deg2rad(60.))+J[0]@s).max())
    # The proximal link has a much smaller proved radius (env.side).
    # For a 10% exploratory touch the global 1.2 m overestimate was inconclusive.
    assert np.linalg.norm(V[0]-J[0],axis=1).max()<.411
    env.side(meshdata(),True)
    y=[-maximum(V0,EY)-(.411*np.deg2rad(float(h))+1.e-6 if j==0 else margin) for j,V0 in enumerate(V)]
    x=[-maximum(V0,-np.array([1.,0.,0.]))+offset[0]-margin for V0 in V]
    assert min(y[:2])>float(wh.radius(hi).upper())+.0001 and min(y)>.1 and min(x)>.52
    b=build_parcel(100,0)
    checks.update(radius=rmax,margin=margin,x=x,y=y)
    checks['sweep']=[shifted(b,a,j,m,offset,budget=margin) for j,m in product(range(3),[False,True])]
    checks['shells']=shells(float(d),offset,float(q))
    assert min(r['lower'] for r in checks['shells'] if r['shell']=='basis')>.05+margin
    checks['seconds']=perf_counter()-now
    checks['complete']=True
    print(name,'passed',round(checks['seconds'],2),flush=True)
    put(key,checks)
    return checks
def one(x):
    name,bits=x
    d,q,k0,k1=TESTS[name]
    r=check('size_'+name,d,q,'.1',k0,k1,bits=bits)
    if not r.get('complete'):put(BASE/f'size_{name}_{bits}_pending.json',r)
    return (name,bits,r.get('complete',False),r['positive'].get('active','-'))
def main(keys,bits):
    BASE.mkdir(exist_ok=True,parents=True)
    with get_context('spawn').Pool(int(os.environ.get('APEX_JOBS','3'))) as pool:
        for r in pool.imap_unordered(one,product(keys,bits)):
            print('result',*r,flush=True)
if __name__=='__main__':
    keys=sys.argv[1] if len(sys.argv)>1 else 'ABCDEFG'
    precision=list(map(int,sys.argv[2:])) or [144,224]
    main(keys,precision)

