"""Additional ledger stress test. Use the same loaded instants as F27."""
from search31 import *
def one31(arg):
    j,kg,cap,guard,kind,init=arg
    tag=f's{j}_{kg}_{round(100*cap)}_{guard}_{kind}_{init}';p=COUPLED/(tag+'.json')
    if p.exists():
        q=jread(p);assert q['script']==sha(__file__) and q['derivative']==sha(Path(__file__).with_name('shear31.py'))
        return q['row']
    t=time.perf_counter();F=custom(j,kind,kg)
    if j==5:F.high[0]=122
    if init=='duty':
        q=row27(j,38,cap)
        prev=custom(j,int(q['kind']),38)
        x=transfer(prev,F,np.array(jread(TR/(q['id']+'.json'))['info']['x']))
    else:x=start27(F,kind,j,kg,cap,init)
    W=loads31(j,38)
    log=[];calls=0
    for i,(res,d0,it)in enumerate([(1.6,guard+1.95,165),(.65,guard+1.10,255)]):
        P=SixDuty(F,W,step=res,guard=d0,extent=cap-.002,radius=12.2,wall=15.9,sep=5.85)
        rec,hist=P.run(x,it,5e-8)
        rec.pop('rho')
        for q in hist:q['epigraph_100MPa']=q.pop('rho')
        log+=[dict(stage=i,**s)for s in hist]
        calls+=rec['calls'];x=rec['x']
    H=custom(j,kind,kg,2);P.F=H
    value=P.duty(H.evaluate(x))[0].max()
    audit=audit27(F.curves(x),j,cap)
    audit['valid']=int(audit['valid']and audit['guard']>guard)
    row=dict(id=tag,j=j,region=REGIONS[j],kg=kg,cap=cap,min_gap=guard,kind=kind,init=init,calls=calls,
             solver=int(rec['success']),residual=rec['margin'],peak=value,**audit,elapsed=time.perf_counter()-t)
    csvout(COUPLED/(tag+'.csv'),log)
    djson(p,dict(script=sha(__file__),derivative=sha(Path(__file__).with_name('shear31.py')),row=row,info=rec))
    return row
def plan31():
    return [(j,kg,cap,1,3,start) for kg in (42,46,50,54)for j,cap in ((5,1.6),(3,1.35))for start in ('absolute','duty')]
def sweep31(workers):

    tasks=plan31();out=[];t=time.perf_counter()
    with Meter('31b_coupled',.6)as m,ProcessPoolExecutor(max_workers=workers)as pool:
        m.stage='optimize all resultants'
        pending={pool.submit(one31,q):q for q in tasks}
        for f in as_completed(pending):
            q=f.result();out.append(q)
            print(q['id'],q['valid'],'peak %.3f gap %.3f calls %d'%(q['peak'],q['guard'],q['calls']),len(out),'elapsed',round(time.perf_counter()-t,1),flush=True)
    csvout('31b_sweep.csv',sorted(out,key=lambda r:r['id']))
    print('total',len(out),'evaluations',sum(q['calls']for q in out),'wall',time.perf_counter()-t)
if __name__=='__main__':sweep31(int(sys.argv[1])if len(sys.argv)>1 else 12)
