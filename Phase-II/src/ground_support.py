"""BV1. Ball-certified half-span and ground access in a three-hinge approximation."""
from arm_bound import *
from functools import lru_cache
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import zlib,sys,pandas as pd
import mechanics as body
OUTBV=OUT/'object'/'ground'
ROM=('0.7','1','1.25','1.35','1.5','1.7','1.89')
NODES=(0,15,30,45,60,75,90)
PITCH=(0,10,20,30)
HEIGHT=('1','0.90','0.75','0.60')
LENGTH=('0.70','1','1.25','1.50','2','2.3164')
KINDS=('basis','narrow','shift','inner')
def rim(pitch,node):
    p=rad(pitch);u=rad(node)
    return (-p.sin()*u.sin(),-u.cos(),p.cos()*u.sin())
@lru_cache(maxsize=4)
def draft(name,r):
    basis=geom(name).copy()
    basis[4:7]/=np.linalg.norm(basis[4:7],axis=1)[:,None]
    lo,hi=np.deg2rad(np.array(bounds(name,r),float)).T
    def vector(weights):
        q=lo+(hi-lo)*np.atleast_2d(weights)
        m,n,k=[Rotation.from_rotvec(b[None,:]*a[:,None]) for a,b in zip(q.T,basis[4:7])]
        return m.apply(basis[1]+n.apply(basis[2]+k.apply(basis[3])))
    a=np.stack(np.meshgrid(*(np.linspace(0,1,n) for n in [11,11,7]),indexing='ij'),axis=-1).reshape(-1,3)
    return vector,a,vector(a)
def approximate_m(name,r,pitch,node):
    fn,x,p=draft(name,r)
    c=np.array([float(k.mid()) for k in rim(pitch,node)])
    def objective(w):return float(fn(w)[0]@c)
    ix=np.argsort(p@c)
    results=[]
    for h in (0,8,35):
        q=minimize(objective,x[ix[h]],method='L-BFGS-B',bounds=[(0,1)]*3,options={'ftol':1.e-14,'gtol':1.e-11})
        results.append((q.fun,q.x))
    a,b=min(results,key=lambda q:q[0])
    return [format(float(t),'.15f') for t in b]
def trial(name,r,pitch,node,frac):
    assert all(Fraction(0)<=Fraction(x)<=Fraction(1) for x in frac)
    theta=[lo+(hi-lo)*Fraction(x) for (lo,hi),x in zip(bounds(name,r),frac)]
    V,U=anatomy(name)
    p,_=point(V,U,[rad(x) for x in theta])
    return dot(rim(pitch,node),p)
@lru_cache(maxsize=2)
def box_eval(name,r):return evaluator(name,r)
def cover(name,r,pitch,node,target,cuts=None,limit=300000):
    c=rim(pitch,node);q=val(target)
    first=((0,0),)*3
    stack=[first]
    hint=box_eval(name,r)
    store=bytearray();leaf=depth=0
    while stack:
        if len(store)>=limit:raise ArithmeticError('partition limit')
        box=stack.pop()
        p,grad,h,rest=hint(box)
        u=[abs(dot(c,g))*d+e for g,d,e in zip(grad,h,rest)]
        # The direction has exactly unit norm by its analytic construction.
        a=dot(c,p)-sum(u)
        if cuts is None:
            j=3 if a>q else max(range(3),key=lambda k:float(u[k].upper()))
        else:j=cuts[len(store)]
        store.append(j)
        if j==3:
            if not a>q:raise ValueError((box,a,q))
            leaf+=1
            depth=max(depth,sum(x[0] for x in box))
        else:
            n,v=box[j]
            if n>=49:raise ArithmeticError('lower bound fails')
            stack.extend([box[:j]+((n+1,2*v+t),)+box[j+1:] for t in (1,0)])
    assert len(store)==2*leaf-1 and (cuts is None or cuts==bytes(store))
    return bytes(store),leaf,depth
def enclosure(name,r,pitch,node,tol=2.e-5):
    weights=approximate_m(name,r,pitch,node)
    v=trial(name,r,pitch,node,weights)
    est=float(v.mid())
    upper=f'{np.ceil(est*1.e10+1.)*1.e-10:.10f}'
    lower=f'{np.floor((est-tol)*1.e10)*1.e-10:.10f}'
    assert v<val(upper) and v>val(lower)
    cuts,count,depth=cover(name,r,pitch,node,lower)
    return dict(name=name,rom=r,pitch=pitch,angle=node,witness=weights,lo=lower,hi=upper,
                leaves=count,depth=depth,n=len(cuts)),cuts
def jobs():
    for name in KINDS:
        for r in ROM:
            modes=list(product(PITCH,NODES[1:])) if name=='basis' or r in ('1','1.5') else []
            yield name,r,[(0,0)]+modes
def solve(j):
    name,r,task=j
    f=OUTBV/'proofs'/(name+'_'+r.replace('.','_')+'.json')
    tree=f.with_suffix('.tree')
    if f.exists() and tree.exists() and get(f)['sha']==sha(tree):return get(f)
    t=perf_counter();allq=[];bits=bytearray()
    for p,a in task:
        u,part=enclosure(name,r,p,a,5.e-8 if a==0 else 2.e-5)
        allq.append(u);bits.extend(part)
    tree.write_bytes(zlib.compress(bytes(bits),9))
    h=dict(name=name,rom=r,prec=ctx.prec,entries=allq,sha=sha(tree),seconds=perf_counter()-t)
    put(f,h)
    return h
def root(name):
    f=OUTBV/'proofs'/(name+'_critical.json')
    tree=f.with_suffix('.tree')
    if f.exists() and tree.exists() and get(f)['sha']==sha(tree):return get(f)
    left=0;right=20000;rows=[];stream=bytearray()
    def query(i):
        r=f'{i/10000:.4f}'
        q,b=enclosure(name,r,0,0,2.e-8)
        rows.append(q);stream.extend(b)
        if val(q['hi'])<0:return False
        if val(q['lo'])>0:return True
        raise ValueError((name,r,'threshold uncertain',q))
    assert query(left)
    if query(right):right=20001;left=20000
    else:
        while right-left>1:
            i=(left+right)//2
            if query(i):left=i
            else:right=i
    tree.write_bytes(zlib.compress(bytes(stream),9))
    h=dict(name=name,bounds=[left/10000,right/10000 if right<=20000 else None],entries=rows,prec=ctx.prec,sha=sha(tree))
    put(f,h);return h
def verify(f):
    r=get(f)
    assert r['prec']==ctx.prec and r['sha']==sha(f.with_suffix('.tree'))
    bits=zlib.decompress(f.with_suffix('.tree').read_bytes())
    n=0
    for item in r['entries']:
        spec=item['name'],item['rom'],item['pitch'],item['angle']
        v=trial(*spec,item['witness'])
        assert v<val(item['hi']) and v>val(item['lo'])
        cuts=bits[n:n+item['n']];n+=item['n']
        _,count,depth=cover(*spec,item['lo'],cuts)
        assert count==item['leaves'] and depth==item['depth']
    assert n==len(bits)
    return n
def run():
    (OUTBV/'proofs').mkdir(exist_ok=True,parents=True)
    start=perf_counter()
    with ProcessPoolExecutor(int(os.getenv('APEX_JOBS','4'))) as pool:
        data=list(jobs());roots=list(pool.map(root,KINDS));rows=[]
        print('angular transitions',[(k['name'],k['bounds']) for k in roots],flush=True)
        for i,table in enumerate(pool.map(solve,data)):
            rows+=table['entries']
            print(i+1,len(data),table['name'],table['rom'],round(table['seconds'],3),len(rows),flush=True)
        todo=sorted((OUTBV/'proofs').glob('*.json'))
        total=sum(pool.map(verify,todo))
    dump(OUTBV/'limits.csv',rows)
    audit=dict(complete=True,elapsed=perf_counter()-start,certificates=len(rows),thresholds=sum(len(x['entries']) for x in roots),
             all_nodes=total,threshold_brackets={k['name']:k['bounds'] for k in roots},digits=ctx.prec,verified=utc())
    print(audit,flush=True)
    put(OUTBV/'support.json',audit)
if __name__=='__main__':run()
