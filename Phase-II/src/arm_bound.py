"""BF4. Branch and bound using real ball arithmetic on continuous angular boxes."""
from io_apex import *
from reach import TYPE,geom,angles,pose,WINDOW
from flint import arb,ctx
from functools import lru_cache
from decimal import Decimal
from fractions import Fraction
from time import perf_counter
from dataclasses import dataclass
from scipy.optimize import differential_evolution,minimize
from scipy.spatial.transform import Rotation
import numpy as np
ctx.prec=112
ROOTOUT=OUT/'object'/'bound'
A=arb
def val(x):
    if isinstance(x,Fraction):return A(int(x.numerator))/int(x.denominator)
    return A(str(x))
def mul(c,v):return c*v[0],c*v[1],c*v[2]
def add(a,b):return a[0]+b[0],a[1]+b[1],a[2]+b[2]
def dot(a,b):return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]
def norm(v):return dot(v,v).sqrt()
def cross(a,b):return a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]
def rot(a,theta):
    s=theta.sin();c=theta.cos()
    def apply(x):
        return add(add(mul(c,x),mul(s,cross(a,x))),mul((1-c)*dot(a,x),a))
    return apply
def anatomy(name):
    u=json.loads((INPUT/'traits'/'arm_facts.json').read_text(encoding='utf-8'),parse_float=Decimal)
    keys=['Shoulder','Elbow','Wrist']
    O=[tuple(val(y) for y in u['pins'][k]) for k in keys]+[tuple(val(y) for y in u['claw']['1' if name=='inner' else '2']['tip'])]
    V=[tuple(val(y) for y in u['axes'][k]) for k in keys]
    B=tuple(add(v,mul(-1,w)) for w,v in zip(O,O[1:]))
    U=tuple(mul(1/norm(x),x) for x in V)
    return B,U
def bounds(name,r):
    a=Fraction(str(r))*(Fraction(7,10) if name=='narrow' else 1)
    x,y=(-15,-12) if name=='shift' else (0,0)
    return [(x-40*a,x),(y,y+45*a),(-Fraction(25,2)*a,Fraction(25,2)*a)]
D=(val('.16'),val('.115'),val('.15'))
def point(B,U,t):
    j,k,w=[rot(a,m) for a,m in zip(U,t)]
    z=w(B[2]);y=k(add(B[1],z));p=j(add(B[0],y))
    grad=(cross(U[0],p),j(cross(U[1],y)),j(k(cross(U[2],z))))
    return p,grad
def rad(v):return val(v)*A.pi()/180
def evaluator(name,r):
    B,U=anatomy(name)
    limits=bounds(name,r);L=[norm(a) for a in B]
    t0=[rad(lo) for lo,hi in limits]
    width=[rad(hi-lo) for lo,hi in limits]
    @lru_cache(maxsize=8192)
    def cell(box):
        h=[w/(1<<(n+1)) for w,(n,i) in zip(width,box)]
        theta=[x+(2*i+1)*y for x,y,(n,i) in zip(t0,h,box)]
        p,grad=point(B,U,theta)
        a,b,c=h
        z=L[2]*(a+b+c);y=L[1]*(a+b)+z;x=L[0]*a+y
        # Split the second order contribution among its coordinates.
        rest=(x*a/2,y*b/2,z*c/2)
        return p,grad,h,rest
    return cell
def project(a,b,L,target):
    x=a[0];y=b[0];delta=add(mul(L,y),mul(-1,x))
    q=tuple(x/d for x,d in zip(delta,D))
    dist=norm(q)
    if not dist>0:return False,-1,-1,[float(k.mid()) for k in a[2]+b[2]]
    c=tuple(t/(d*dist) for t,d in zip(q,D))
    scale=norm(c)
    def radius(k):
        p,G,h,rest=k
        return [abs(dot(c,t))*s+scale*r for t,s,r in zip(G,h,rest)]
    ra=radius(a);rb=radius(b)
    slope=dot(c,y)-sum(rb)
    low=L*slope-dot(c,x)-sum(ra)
    ok=(low>target and slope>0)
    return ok,float(low.lower()),float(slope.lower()),[float(x.mid()) for x in ra]+[float((x*L).mid()) for x in rb]
def certify(name='basis',r='1',length='1.5',target='1',budget=1200000):
    start=perf_counter()
    old=evaluator(name,'1');new=old if r=='1' else evaluator(name,r)
    L=val(length);target0=val(target)
    initial=((0,0),)*6
    stack=[initial];i=0;count=0;depth=0;minx=1.e8;miny=1.e8;vol=Fraction(0)
    cuts=[];opened=[]
    while stack and i<budget:
        box=stack.pop()
        s,y,z,k=project(old(box[:3]),new(box[3:]),L,target0)
        i+=1
        if s:
            count+=1
            d=sum(n for n,j in box)
            depth=max(d,depth)
            vol+=Fraction(1,1<<d)
            minx=min(minx,y);miny=min(miny,z)
            cuts.append(6)
        else:
            j=max(range(6),key=k.__getitem__)
            n,v=box[j]
            if n>=47:
                opened.append(box)
                break
            for h in [1,0]:stack.append(box[:j]+((n+1,2*v+h),)+box[j+1:])
            cuts.append(j)
    ok=vol==1 and not stack and not opened
    if ok:assert i==2*count-1
    log=dict(name=name,r=r,length=length,target=target,cells=i,pruned=count,depth=depth,complete=ok,fraction=str(vol),remaining=len(stack)+len(opened),
            min_bound_approx=minx,min_slope_approx=miny,elapsed=perf_counter()-start,digits=ctx.prec,meaning='A pass uses real-ball comparisons. Printed minima are diagnostics.')
    return log,bytes(cuts)
def check_tree(meta,cuts):
    """Replay the stored dyadic decisions with fresh inequalities."""
    name=meta['name'];r=meta['r']
    old=evaluator(name,'1');new=evaluator(name,r);L=val(meta['length']);u=val(meta['target'])
    stack=[((0,0),)*6]
    for j in cuts:
        b=stack.pop()
        if j==6:
            if not project(old(b[:3]),new(b[3:]),L,u)[0]:raise ValueError('Uncertified leaf')
        else:
            n,v=b[j]
            for h in [1,0]:stack.append(b[:j]+((n+1,2*v+h),)+b[j+1:])
    if stack or len(cuts)!=meta['cells']:raise ValueError('Incomplete partition')
    return True
def save_certificate(*args):
    import zlib
    ROOTOUT.mkdir(exist_ok=True,parents=True)
    log,cuts=certify(*args)
    if log['complete']:
        f=ROOTOUT/('_'.join(args)+'.tree')
        f.write_bytes(zlib.compress(cuts,9));log.update(tree=f.name,sha=sha(f))
        put(ROOTOUT/(f.stem+'.json'),log)
    print(log,flush=True)
    return log
def approximate(name,r,length,obj='distance',seed=445107,initial=None):
    T=geom(name)
    ranges=np.array(bounds(name,'1')+bounds(name,r),float)
    theta=np.deg2rad(ranges)
    if obj=='length':
        # At fixed points the feasible scale interval is a quadratic sublevel set.
        d0,d1=1.,2.5
    def vec(v):
        a,b,c=[Rotation.from_rotvec(t[:,None]*ax) for ax,t in zip(T[4:7],v.T)]
        return a.apply(T[1]+b.apply(T[2]+c.apply(T[3])))/WINDOW
    def loss(u):
        m=u.ndim==1
        x=np.atleast_2d(u.T)
        z=theta[:,0]+(theta[:,1]-theta[:,0])*x
        v,y=vec(z[:,:3]),vec(z[:,3:])
        if obj=='distance':f=np.linalg.norm(v-length*y,axis=1)
        else:
            gain=np.sum(v*y,1);wt=np.sum(y*y,1)
            h=gain/wt
            d=1.-np.sum((v-y*h[:,None])**2,1)
            f=np.where(d>0.,-h-np.sqrt(np.maximum(d,0)/wt),np.minimum(-h+np.sqrt(np.maximum(-d,0)/wt),6.))
        return float(f[0]) if m else f
    q=differential_evolution(loss,[(0.,1.)]*6,seed=seed,strategy='best1bin',popsize=17,maxiter=300,vectorized=True,
        polish=True,tol=1e-10,updating='deferred',x0=initial)
    return q.x,float(q.fun) if obj=='distance' else -float(q.fun)
def witness(name,r,L,weights):
    b,u=anatomy(name)
    frac=[format(float(k),'.15f') for k in weights]
    theta=[x+(y-x)*Fraction(z) for (x,y),z in zip(bounds(name,'1')+bounds(name,r),frac)]
    assert all(Fraction(0)<=Fraction(v)<=1 for v in frac)
    x,v=point(b,u,[rad(k) for k in theta[:3]])
    y,w=point(b,u,[rad(k) for k in theta[3:]])
    q=add(x,mul(-val(L),y));d=norm(tuple(t/e for t,e in zip(q,D)))
    return d,dict(name=name,r=r,L=str(L),normalized=frac,angle_deg_approx=[float(b) for b in theta],distance_approx=float(d),within=bool(d<1))
def certify_all():
    import zlib
    ROOTOUT.mkdir(exist_ok=True,parents=True)
    rows=[];wits=[]
    for name in TYPE:
        for r in ('1','1.35'):
            u,d=approximate(name,r,1.5)
            z,length=approximate(name,r,1.5,'length',initial=u)
            a,wi=witness(name,r,'1.5',u);wits.append(wi)
            assert a<d+1.e-6
            pitch=.0002
            lo=round(np.floor((length-1.e-6)/pitch)*pitch,4)
            hi=round(lo+pitch,4)
            dist,ww=witness(name,r,str(lo),z)
            wits.append(ww)
            if not dist<1:raise ValueError(ww)
            spec=[(str(hi),'1')]
            if d>1.:spec.append(('1.5',str(np.floor((d-.0001)*1000)/1000)))
            for ceiling,threshold in spec:
                f=ROOTOUT/('_'.join([name,r,ceiling,threshold])+'.json')
                if f.exists():log=get(f)
                else:log=save_certificate(name,r,ceiling,threshold)
                if not log['complete']:break
            rows.append(dict(name=name,ROM=r,lo=lo,hi=hi,pass_lower=ww['within'],pass_upper=log['complete'],D150_approx=d,
                     D150_certain_lb=spec[1][1] if len(spec)>1 and log['complete'] else '',D150_certain_inside=wi['within']))
            dump(ROOTOUT/'envelopes.csv',rows);put(ROOTOUT/'feasible.json',wits)
def verify():
    import zlib
    ctx.prec=168
    logs=[]
    for f in sorted(ROOTOUT.glob('*.tree')):
        log=get(f.with_suffix('.json'))
        assert sha(f)==log['sha']
        check_tree(log,zlib.decompress(f.read_bytes()))
        logs.append(dict(file=f.name,sha=sha(f),leaves=log['pruned'],visited=log['cells'],digits_bits=ctx.prec))
    for row in get(ROOTOUT/'feasible.json'):
        d,h=witness(row['name'],row['r'],row['L'],[float(v) for v in row['normalized']])
        assert h['within']==row['within'] and h['normalized']==row['normalized']
    dump(ROOTOUT/'verification.csv',logs)
    print('Replayed',len(logs),'interval partitions with',sum(u['leaves'] for u in logs),'leaves',flush=True)
if __name__=='__main__':
    import sys
    if '--verify-only' not in sys.argv:certify_all()
    verify()