"""Re-optimize a peak over four- and six-input critical instants.
The full time histories and independent positions are evaluated later.
"""
from shear31 import *
from map27 import row27
from motion24 import filt,NAMES
from monitor import Meter
from scipy.spatial import ConvexHull
from concurrent.futures import ProcessPoolExecutor,as_completed
COUPLED=OUT/'coupled31'
def train31():
    COUPLED.mkdir(exist_ok=True)
    db={}
    old=csvin('27b_peaks.csv')
    new=csvin('26_27_fine_peaks.csv')
    base=OUT/'live27'
    for j,kg in itertools.product((5,3),(0,38)):
        b='F27' if kg else 'W27'
        samples=[]
        for q in jread(base/'lock.json')['jobs']:
            if q['body']!=b or q['arm']!='K'or int(q['case'][1:])>4:continue
            p=base/'runs'/q['trial']
            meta=jread(p/'meta.json')
            assert sha(p/'loads.npz')==meta['load_sha']
            with np.load(p/'loads.npz')as z:W=filt(z['wrench'],50)
            for k in (j-3,j):
                i=list(NAMES).index(k)
                target=lambda r:r['body']==b and r['case']==q['case']and r['arm']=='K'and r['law']==q['law']and int(r['shaft'])==k
                t0=next(int(r['step'])-1 for r in old if target(r)and r['loads']==b)
                t1=next(int(r['step'])-1 for r in new if target(r))
                times=np.unique(np.array([t0,t1])[:,None]+np.arange(-2,3)*200)
                for t in times:
                    w=W[t,i,:].copy()
                    if k<3:w[[1,3,5]]*=-1
                    w[1:]/=1.e3
                    samples.append(dict(stem=q['trial'],shaft=k,step=t+1,
                          **dict(zip(['F','Mx','My','T','Vx','Vy'],w))))
        csvout(COUPLED/f'train{j}_{kg}.csv',samples)
        print(j,kg,len(samples))
@lru_cache(None)
def loads31(j,kg):
    rows=csvin(COUPLED/f'train{j}_{kg}.csv')
    return np.array([[float(q[t]) for t in ('F','Mx','My','T','Vx','Vy')] for q in rows])
class SixDuty(Duty):
    def duty(self,a):
        W=self.loads
        P=a['B'][:,:2]
        T,DT=force31(self.F,a)
        g=W[:,0]/self.F.A+P@W[:,1:3].T
        h=T@W[:,3:].T
        f=g*g+3*h*h
        k=f.argmax(axis=1);r=np.arange(len(k));x=np.sqrt(f[r,k])
        s=np.einsum('ni,nij->nj',W[k,1:3],a['DB'][:,:2,:])*g[r,k,None]
        dv=np.einsum('ni,nij->nj',W[k,3:],DT)*h[r,k,None]
        return x,(s+3.*dv)/x[:,None]
def one31(arg):
    j,kg,cap,guard,kind,init=arg
    tag=f's{j}_{kg}_{round(100*cap)}_{guard}_{kind}_{init}';p=COUPLED/(tag+'.json')
    if p.exists():
        q=jread(p);assert q['script']==sha(__file__) and q['derivative']==sha(Path(__file__).with_name('shear31.py'))
        return q['row']
    t=time.perf_counter();F=custom(j,kind,kg)
    if j==5:F.high[0]=122
    if init=='duty':
        q=row27(j,kg,cap)
        prev=custom(j,int(q['kind']),kg)
        x=transfer(prev,F,np.array(jread(TR/(q['id']+'.json'))['info']['x']))
    else:x=start27(F,kind,j,kg,cap,init)
    W=loads31(j,kg)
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
    tasks=[]
    for kg in (0,38):
        for j,cap in [(5,1.6),(5,1.35),(3,1.2),(3,1.35)]:
            for guard,init in itertools.product((1,5,10),('duty','absolute')):
                tasks.append((j,kg,cap,guard,3,init))
    return tasks
def sweep31(workers):
    train31()
    tasks=plan31();out=[];t=time.perf_counter()
    with Meter('31_coupled',.6)as m,ProcessPoolExecutor(max_workers=workers)as pool:
        m.stage='optimize all resultants'
        pending={pool.submit(one31,q):q for q in tasks}
        for f in as_completed(pending):
            q=f.result();out.append(q)
            print(q['id'],q['valid'],'peak %.3f gap %.3f calls %d'%(q['peak'],q['guard'],q['calls']),len(out),'elapsed',round(time.perf_counter()-t,1),flush=True)
    csvout('31_sweep.csv',sorted(out,key=lambda r:r['id']))
    print('total',len(out),'evaluations',sum(q['calls']for q in out),'wall',time.perf_counter()-t)
if __name__=='__main__':sweep31(int(sys.argv[1])if len(sys.argv)>1 else 12)
