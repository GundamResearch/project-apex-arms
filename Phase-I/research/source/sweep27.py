"""Duty-specific sweep, with a separate material ledger and cost for occupied space."""
from loads27 import *
MASS27=(0,8,16,24,32,38)
CAP27={5:(1.2,1.35,1.4,1.5,1.6),3:(1.2,1.35)}
def start27(F,kind,j,kg,cap,init):
    if init=='ellipse':x=F.initial()
    else:
        r=best25(j,min(1.4,cap))
        f=family(j,int(r['kind']))
        x=transfer(f,F,np.array(jread(ABS/(r['id']+'.json'))['info']['x']))
    if j==3:
        for i,_,_ in F.layout:x[i]+=kg*.23
    if j==5:x[0]=max(F.low[0],x[0]-kg*.21)
    return np.clip(x,F.low,F.high)
def audit27(sec,j,cap):
    d=audit(sec)
    ext=max((xy(p[0].grid(8192,0)[0])@envelope(j).T).max()for p in sec)
    gap=clearance(j,sec)
    gross=sum(p[0].geometry()[0]for p in sec)/sum(polygon(q[0])[0]for q in outlines('S',j))
    ok=gap>1. and ext<cap-.00004 and d['min_wall_mm']>15.2 and d['radius_min_mm']>10 and (
        d['gap_mm']<0 or d['gap_mm']>5.2)
    return dict(valid=int(ok),support=ext,guard=gap,wall=d['min_wall_mm'],gap=d['gap_mm'],min_radius=d['radius_min_mm'],
        gross=gross,area=d['area'])
def solve27(arg):
    j,kg,cap,kind,init=arg
    uid=f'd{j}_{kg:02d}_{round(cap*100):03d}_{kind}_{init}'
    file=TR/(uid+'.json')
    if file.exists():
        h=jread(file);assert h['script']==sha(__file__)
        return h['row']
    t=time.perf_counter()
    F=custom(j,kind,kg)
    if j==5:F.high[0]=122
    x=start27(F,kind,j,kg,cap,init)
    v=drive27(j,'early')
    log=[];calls=0
    for i,(res,guard,iters) in enumerate([(1.8,2.8,175),(.65,1.9,270)]):
        P=Duty(F,v,step=res,guard=guard,extent=cap-.002,radius=12.2,wall=15.8,sep=5.8)
        rec,hist=P.run(x,iters,3e-8)
        rec.pop('rho')
        for q in hist:q['epigraph_100MPa']=q.pop('rho')
        log+=[dict(stage=i,**s)for s in hist]
        calls+=rec['calls'];x=rec['x']
    D=custom(j,kind,kg,2)
    q=D.evaluate(x)
    crit=P.duty(q)[0].max()
    P.loads=drive27(j,'all')
    whole=P.duty(q)[0].max()
    geo=audit27(F.curves(x),j,cap)
    row=dict(id=uid,j=j,region=REGIONS[j],kg=kg,cap=cap,kind=kind,init=init,calls=calls,success=int(rec['success']),
        loaded=len(v),peak=crit,expanded=whole,margin=rec['margin'],**geo,elapsed=time.perf_counter()-t)
    csvout(TR/(uid+'.csv'),log)
    djson(file,dict(script=sha(__file__),row=row,info=rec))
    return row
def targets27():
    for j in (5,3):
        for kg,cap,(kind,start)in itertools.product(MASS27,CAP27[j],[(2,'absolute'),(3,'absolute'),(3,'ellipse')]):
            yield j,kg,cap,kind,start
def frontier27():
    rec=csvin('27_sweep.csv');rows=[]
    for j in (5,3):
        for kg,cap in itertools.product(MASS27,CAP27[j]):
            opts=[r for r in rec if int(r['j'])==j and int(r['kg'])==kg and float(r['cap'])==cap and int(r['valid'])]
            if not opts:continue
            s=min(opts,key=lambda r:(float(r['peak']),r['id']))
            rows.append(s)
            print(s['id'],round(float(s['peak']),2),round(float(s['expanded']),2),round(float(s['gross']),3))
    csvout('27_frontier.csv',rows)
    return rows
def main27():
    from monitor import Meter
    TR.mkdir(exist_ok=True)
    T=time.perf_counter()
    tasks=list(targets27());out=[];exceptions=[]
    with Meter('27_sweep',.5)as m, ProcessPoolExecutor(max_workers=15)as pool:
        m.stage='directional peak'
        fut={pool.submit(solve27,u):u for u in tasks}
        for f in as_completed(fut):
            try:r=f.result()
            except Exception:
                traceback.print_exc();exceptions.append(fut[f]);continue
            out.append(r)
            print(r['id'],r['valid'],'peak %.3f full set %.3f'%(r['peak'],r['expanded']),len(out),'of',len(tasks),flush=True)
    print('failed',exceptions,flush=True)
    csvout('27_sweep.csv',sorted(out,key=lambda q:q['id']))
    frontier27()
    print('optimizations',len(out),'calls',sum(r['calls']for r in out),'elapsed',time.perf_counter()-T,flush=True)
if __name__=='__main__':main27()
