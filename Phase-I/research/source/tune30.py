"""Is a line an adequate free-path test? Sweep an explicit exclusion distance."""
from loads27 import *
from freeze25 import fixed25
from monitor import Meter
AIR=OUT/'buffer30'
def fit30(arg):
    j,cap,d0,kind=arg
    name=f'h{j}_{round(100*cap):03d}_{int(d0):02d}_{kind}'
    p=AIR/(name+'.json')
    if p.exists():
        q=jread(p)
        assert q['script']==sha(__file__)
        return q['row']
    t=time.perf_counter()
    F=family(j,kind)
    r=best25(j,min(cap,1.40))
    f=family(j,int(r['kind']))
    x=transfer(f,F,np.array(jread(ABS/(r['id']+'.json'))['info']['x']))
    calls=0;log=[]
    for i,(step,guard,n0,limit)in enumerate([(1.7,d0+1.95,128,165),(.68,d0+1.10,176,260)]):
        C=Duty(F,drive27(j,'early'),step=step,guard=guard,extent=cap-.002,radius=12.,wall=15.9,sep=5.8)

        a,path=C.run(x,limit,3e-8)
        a.pop('rho')
        for line in path:line['epigraph_100MPa']=line.pop('rho')
        calls+=a['calls'];log+=[dict(stage=i,**s)for s in path];x=a['x']
    sec=F.curves(x);gap=clearance(j,sec)
    d=audit(sec)
    ext=max((xy(p[0].grid(8192,0)[0])@envelope(j).T).max()for p in sec)
    gross=sum(p[0].geometry()[0]for p in sec)/sum(polygon(q[0])[0]for q in outlines('S',j))
    ok=gap>d0 and ext<cap-.00004 and d['min_wall_mm']>=15.2 and d['radius_min_mm']>10 and(
        d['gap_mm']<0 or d['gap_mm']>5.2)
    q=family(j,kind,2).evaluate(x)
    rho=max(ratio_fast(q['B'],target(j,(s,),224))[0]for s in (5.,15.))
    early=C.duty(q)[0].max()
    C.loads=drive27(j,'all')
    peak=C.duty(q)[0].max()
    rec=dict(id=name,early=early,expanded=peak,j=j,region=REGIONS[j],cap=cap,tube=d0,kind=kind,valid=int(ok),calls=calls,status=int(a['success']),
           rho=rho,gain=1./rho,guard=gap,support=ext,gross=gross,wall=d['min_wall_mm'],min_radius=d['radius_min_mm'],
           gap=d['gap_mm'],elapsed=time.perf_counter()-t)
    csvout(AIR/(name+'.csv'),log)
    djson(p,dict(script=sha(__file__),row=rec,info=a))
    return rec
def run30(tasks,label):
    AIR.mkdir(exist_ok=True)
    out=[];t=time.perf_counter()
    with Meter(label,.4)as m,ProcessPoolExecutor(max_workers=8)as pool:
        m.stage='buffer'
        pending={pool.submit(fit30,arg):arg for arg in tasks}
        for f in as_completed(pending):
            q=f.result();out.append(q)
            print(q['id'],q['valid'],'gain %.4f guard %.3f wall %.3f'%(q['gain'],q['guard'],q['wall']),flush=True)
    csvout(label+'.csv',sorted(out,key=lambda q:q['id']))
    print(len(out),sum(q['calls']for q in out),time.perf_counter()-t)
if __name__=='__main__':
    u=[(5,c)for c in (1.35,1.40,1.45,1.50,1.55,1.60)]+[(3,c)for c in (1.20,1.35)]
    run30([(j,c,h,k) for j,c in u for h in (5.,10.)for k in (2,3)],'30_duty')
