"""Unmodified free crossings in the design loss. No adjustment of muscle routes."""
from abolish25 import *
from freeze23 import preferred
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor,as_completed
ABS=OUT/'absolute25'
CAP25=(1.15,1.20,1.225,1.25,1.275,1.30,1.325,1.35,1.375,1.40)
def jobs25():
    for cap in CAP25:
        for j in REGIONS:
            for typ in [(2,'C'),(3,'ellipse'),(3,'C')]:
                yield j,cap,*typ
@lru_cache(None)
def reduced(j,res):return reduce_points(j,res)
def clearance(j,sec,z=None):
    if z is None:z=rawpoints(j)
    minimum=np.inf
    for pair in sec:
        q=pair[0]
        g=q.grid(16384,0)[0]
        c=q.c[len(q.c)//2]-np.conj(q.c[len(q.c)//2+2])
        idx=np.rint(np.angle(z-c)*len(g)/(2*np.pi)).astype(int)%len(g)
        d=cKDTree(xy(g)).query(xy(z))[0]
        signed=np.where(abs(z-c)>abs(g[idx]-c),d,-d)
        minimum=min(minimum,np.min(signed)-sum(abs(q.k*q.c))*np.pi/len(g))
    return minimum
def fit25(job):
    j,cap,kind,name=job
    uid=f'a{j}_{round(1000*cap):04d}_{kind}_{name}'
    file=ABS/(uid+'.json')
    if file.exists():
        a=jread(file)
        assert a['script']==sha(__file__)
        return a['row']
    t=time.perf_counter()
    F=family(j,kind)
    if name=='C':
        f,x0=readopt(preferred(j,1.2)['id'])
        x=transfer(f,F,x0)
    else:x=F.initial()
    log=[];calls=0
    for step,(res,guard,n0,iters)in enumerate([(2.,2.8,112,190),(.68,1.80,176,300)]):
        P=Challenge(F,(5.,15.),n0=n0,guard=guard,extent=cap-.0022,radius=12.,wall=15.9,sep=5.75)
        P.W=reduced(j,res)
        rec,path=P.run(x,limit=iters,tol=4e-8)
        x=rec['x'];log+=[dict(stage=step,**r)for r in path]
        calls+=rec['calls']
    sec=F.curves(x)
    gap=clearance(j,sec)
    d=audit(sec)
    ext=max((xy(p[0].grid(8192,0)[0])@envelope(j).T).max()for p in sec)
    gross=sum(p[0].geometry()[0]for p in sec)/sum(polygon(q[0])[0]for q in outlines('S',j))
    ok=gap>=1. and ext<cap-.00004 and d['min_wall_mm']>=15.2 and d['radius_min_mm']>=10.05 and (
        d['gap_mm']<0 or d['gap_mm']>5.2)
    F2=family(j,kind,3)
    a=F2.evaluate(x)
    ratios={f's{w:g}':ratio_fast(a['B'],target(j,(w,),224))[0]for w in sorted(SIGMAS)}
    rmax=max(ratios.values())
    row=dict(id=uid,j=j,region=REGIONS[j],cap=cap,kind=kind,init=name,valid=int(ok),calls=calls,status=int(rec['success']),
           sampled_rho=rec['rho'],rho=rmax,gain=1./rmax,guard=gap,support=ext,gross=gross,
           wall=d['min_wall_mm'],min_radius=d['radius_min_mm'],gap=d['gap_mm'],**ratios,elapsed=time.perf_counter()-t)
    csvout(ABS/(uid+'.csv'),log)
    djson(file,dict(script=sha(__file__),row=row,info=rec))
    return row
def best25(j,cap):
    data=csvin('25_sweep.csv')
    return min([r for r in data if int(r['j'])==j and float(r['cap'])==cap and int(r['valid'])],key=lambda r:(float(r['rho']),r['id']))
def use25(j,cap):
    rec=best25(j,cap)
    f=family(j,int(rec['kind']))
    x=np.array(jread(ABS/(rec['id']+'.json'))['info']['x'])
    return f.curves(x)
def run25(workers):
    from monitor import Meter
    ABS.mkdir(exist_ok=True)
    jobs=list(jobs25());out=[];t=time.perf_counter()
    with Meter('25_absolute',.4)as meter,ProcessPoolExecutor(max_workers=workers)as pool:
        meter.stage='absolute_clearance'
        fut={pool.submit(fit25,q):q for q in jobs}
        for f in as_completed(fut):
            r=f.result();out.append(r)
            print(r['id'],r['valid'],'clear %.3f gain %.4f'%(r['guard'],r['gain']),flush=True)
    csvout('25_sweep.csv',sorted(out,key=lambda q:q['id']))
    rows=[best25(j,c)for j in REGIONS for c in CAP25]
    csvout('25_frontier.csv',rows)
    for row in rows:print('best',row['id'],row['gain'],row['guard'])
    print('evaluations',sum(r['calls']for r in out),'elapsed',time.perf_counter()-t)
if __name__=='__main__':run25(10)
