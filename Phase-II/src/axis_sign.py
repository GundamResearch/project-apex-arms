"""BZ3. Directed derivatives for movement through any shoulder axis in a cap."""
from axis_cone import *
from steer_arm import ball_axis
from allocation import axes as units
import sys
from concurrent.futures import ProcessPoolExecutor
SPECS=['proximal','exchange','proportional','comparative','threshold']
def cases():
    for stop,tilt,key in product([40,50,60],[0,5,8,10,15,20,25,30,40],SPECS):
        yield dict(stop=stop,tilt=tilt,measure=key)
def blend(key,threshold):
    f=units()[-1]
    # Always bound above. Negative of exchange tests the minimum inward shift.
    return {'proximal':(A(1),A(0)),'exchange':(A(1),A(-1)),'proportional':(1-f,f),
         'comparative':(val('.623527'),val('.376473')),'threshold':(1-threshold,threshold)}[key]
def limits(c):return [(0,c['stop']),(0,c['stop']*9/8),(0,c['tilt']),(0,360)]
def scalar(x):
    return float(x.mid())
def approx(c):
    from steer_arm import basis
    A0,B,C=basis()
    p,q,_,v,f=units()
    p,q,v=[np.array([scalar(x) for x in z]) for z in (p,q,v)]
    bounds0=np.deg2rad(limits(c))
    mode=c['measure'];k0,k1=[scalar(x) for x in blend(mode,A(0))]
    def obj(S):
        s,e,d,g=np.atleast_2d(S).T
        a=(np.cos(d)[:,None]*A0+np.sin(d)[:,None]*(np.cos(g)[:,None]*B+np.sin(g)[:,None]*C))
        h=Rotation.from_rotvec(-s[:,None]*a).apply([0.,1.,0.])
        u=h@p;z=np.einsum('ij,ij->i',Rotation.from_rotvec(e[:,None]*v).apply(q),h)
        if mode=='threshold':return np.where(z>u,-u/np.maximum(z-u,1.e-12),10.)
        else:return -(k0*u+k1*z)
    G=np.stack(np.meshgrid(*[np.linspace(a,b,l) for (a,b),l in zip(bounds0,[5,6,4,18])]),-1).reshape(-1,4)
    order=np.argsort(obj(G));x=None
    for j in [0,2,10,20,40,65]:
        r=minimize(lambda v:obj(v)[0],G[order[j]],bounds=bounds0,tol=1.e-12,method='L-BFGS-B')
        if x is None or r.fun<x.fun:x=r
    return [f'{v:.12f}' for v in np.clip(np.rad2deg(x.x),*np.array(limits(c)).T)]
def exact_at(c,z):
    s,e,d,g=[rad(v) for v in z]
    for t,(lo,hi) in zip(z,limits(c)):assert Fraction(str(lo))<=Fraction(t)<=Fraction(str(hi))
    h=rig(s,d,g)[0]
    p,q,_,v,f=units()
    u=dot(p,h);z=dot(q,rot(v,-e)(h))
    if c['measure']=='threshold':
        assert z>u and 0>u
        return -u/(z-u)
    a,b=blend(c['measure'],A(0))
    return u*a+z*b
def cover(c,target,trace=None,max_n=150000):
    key=c['measure'];limit=val(target)
    p,q,_,v,f=units();a,b=blend(key,limit)
    if key=='threshold':
        assert 0<limit<1
        limit=A(0)
    p=mul(a,p);q=mul(b,q)
    low=[rad(i) for i,j in limits(c)]
    widths=[rad(j-i) for i,j in limits(c)]
    H=curvature(abs(a)+abs(b),abs(b),A(0),widths[2])
    @lru_cache(maxsize=8192)
    def cell(j,n,i):
        h=widths[j]/(1<<(n+1))
        return low[j]+(2*i+1)*h,h
    @lru_cache(maxsize=8192)
    def fore(n,i):
        theta=cell(1,n,i)[0]
        u=rot(v,theta)(q)
        return add(p,u),cross(v,u)
    @lru_cache(maxsize=8192)
    def h0(x,z,y):return rig(cell(0,*x)[0],cell(2,*z)[0],cell(3,*y)[0])
    @lru_cache(maxsize=8192)
    def bounds2(nn):
        m=[widths[j]/(1<<(n+1)) for j,n in enumerate(nn)]
        k=[0,1,3,4]
        r=[m[i]*sum(m[j]*H[g][w] for j,w in enumerate(k))/2 for i,g in enumerate(k)]
        return m,sum(r),[float(x.mid()) for x in r]
    stack=[((0,0),)*4];decisions=bytearray();volume=Fraction(0);depth=0
    while stack:
        p0=stack.pop()
        u,ds,dd,dg=h0(p0[0],p0[2],p0[3]);q0,de=fore(*p0[1])
        h,curv,pick=bounds2(tuple(j[0] for j in p0))
        lin=abs(dot(ds,q0))*h[0]+abs(dot(u,de))*h[1]+abs(dot(dd,q0))*h[2]+abs(dot(dg,q0))*h[3]
        upper=dot(u,q0)+lin+curv
        if p0[0][1]==0 and not upper<limit:
            # If derivative along s is negative everywhere, all axis labels at s=0
            # describe one identical position. Eliminate three coordinates exactly.
            slope=dot(ds,q0)+sum(H[0][j]*t for j,t in zip([0,1,3,4],h))
            if slope<0:upper=q0[1]+abs(de[1])*h[1]+abs(b)*h[1]*h[1]/2
            elif key=='exchange' and h[0]<val('.2'):
                def iv(j):
                    v0,h0=cell(j,*p0[j])
                    return (v0-h0).union(v0+h0)
                z=add(p,rot(v,iv(1))(q))
                axis=ball_axis(iv(2),iv(3))
                rate=cross(axis,z)[1]+(axis[1]*dot(axis,z)-z[1])*A(0).union(h[0].tan())
                u0=q0[1]+abs(de[1])*h[1]+abs(b)*h[1]*h[1]/2
                if rate<0:upper=u0
                elif u0+rate*2*h[0]<limit:upper=u0+rate*2*h[0]
        if trace is not None:j=trace[len(decisions)]
        else:j=4 if upper<limit else int(np.argmax(pick))
        if j==4:
            assert upper<limit
            k=sum(n for n,i in p0);depth=max(depth,k)
            volume+=Fraction(1,1<<k)
        else:
            k,l=p0[j]
            if k>=38 or len(decisions)>max_n:raise ArithmeticError((c,target,len(decisions),upper))
            for bit in (1,0):stack.append(p0[:j]+((k+1,2*l+bit),)+p0[j+1:])
        decisions.append(j)
    assert volume==1
    return bytes(decisions),depth
def solve(c):
    witness=approx(c)
    a=exact_at(c,witness)
    sign=-1 if c['measure']=='threshold' else 1
    for gap in ([1.e-5,1.e-4,1.e-3,.005,.01,.025,.05] if c['measure']=='exchange' else [1.e-6,1.e-5,1.e-4,1.e-3]):
        target=f'{scalar(a)+sign*gap:.10f}'
        try:tr,d=cover(c,target,max_n=45000)
        except ArithmeticError:continue
        assert sign*(val(target)-a)>0
        return c|dict(witness=witness,metric=scalar(a),certified=target,n=len(tr),depth=d),tr
    raise ValueError((c,a))
def replay(args):
    c,r,tr=args
    assert all(c[k]==r[k] for k in c)
    t=val(r['certified']);a=exact_at(c,r['witness'])
    assert abs(t-a)<val('.0501') and ((t<a) if c['measure']=='threshold' else (t>a))
    steps,d=cover(c,r['certified'],tr)
    assert tr==steps and d==r['depth']
    return len(steps)
def main():
    t=perf_counter();f=BZ/'signs.dat';spec=BZ/'directions.json'
    jobs=int(os.environ.get('APEX_JOBS',8))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        if 'verify' not in sys.argv:
            result=[];tr=bytearray()
            for i,(r,l) in enumerate(pool.map(solve,cases())):
                result.append(r);tr.extend(l)
                if i%20==19:print(i+1,len(tr),round(perf_counter()-t,2),flush=True)
            f.write_bytes(zlib.compress(bytes(tr),9));df=pd.DataFrame(result)
            put(spec,dict(sha=sha(f),rows=result,seconds=perf_counter()-t,nodes=len(tr),jobs=jobs))
            df.to_csv(BZ/'directions.csv',index=False)
        z=get(spec)
        assert z['sha']==sha(f)
        tr=zlib.decompress(f.read_bytes());k=0;items=[]
        for c,r in zip(cases(),z['rows'],strict=True):
            n=r['n'];items.append((c,r,tr[k:k+n]));k+=n
        nodes=sum(pool.map(replay,items))
        assert nodes==len(tr)==k==z['nodes']
        print('verified',len(items),nodes,round(perf_counter()-t,2))
    df=pd.read_csv(BZ/'directions.csv')
    df.loc[df.measure=='exchange','certified']*=-1
    print(df.pivot(index=['stop','tilt'],columns='measure',values='certified').round(6))
if __name__=='__main__':main()
