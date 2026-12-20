"""AQ. Deterministic and finite three-type histories at the same singular point."""
from middle import *
from native import arr
from counts import compiled,make_seed
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
AQ=OUT/'three'
SEED=222553323
@lru_cache(maxsize=1)
def backend():
    a=compiled('three',['draws.h','three.c'],False)
    a.three_run.argtypes=[C.c_void_p]*3+[C.c_int,C.c_uint64,C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_void_p]
    a.three_run.restype=C.c_int
    return a
def setup(a,cap):
    m=a.m;w=m.w
    assert m.G==2 and m.n==8
    return arr(np.r_[w.survival,w.selection,w.interference,w.immigration,cap,m.k,m.growth.ravel(),m.src,m.T[3].ravel()])
def start(par,tab,x,scale,seed,end,times=()):
    assert len(x)==19 and len(par)==96 and tab.shape==(3,34)
    obs=np.array(times,dtype=np.int32)
    y=np.full((len(obs),22),np.nan)
    diag=np.zeros(8)
    p,q,r=arr(par),arr(tab),arr(x)
    z=backend().three_run(p.ctypes.data,q.ctypes.data,r.ctypes.data,scale,seed,obs.ctypes.data,len(obs),end,y.ctypes.data,diag.ctypes.data)
    if z<0 or (scale==0 and z!=len(times)):raise RuntimeError(('three',z))
    return y[:z],diag
def weights3(n0,f,r):
    return np.r_[n0*np.array(f),r]
def fmt(v):
    return dict(left=v[0],mid=v[1],right=v[2],N=v[:3].sum(),middle=v[1]/sum(v[:3]),hi=v[2]/sum(v[:3]))
def exact():
    a=spec();z,y,cap=anchor(a)
    par=setup(a,cap)
    histories=[];checks=[];snapshots=[]
    for t in [.025,.05,.10]:
        horizon=int(round(625./(t*t)))
        times=np.unique(np.r_[np.arange(0,11),np.rint(np.geomspace(1,horizon,400)),np.rint(np.linspace(0,horizon,401)),[100,1000,4480,25000]]).astype(int)
        for h in HS:
            tab=spread(a,h,[-t,0.,t])
            co=one_pair(a,y,cap,t,h)[0]
            n=co[:2].sum();pi=co[1]/n
            opts={'low_start':weights3(n,[.9,0.,.1],co[2:]),
                  'high_start':weights3(n,[.1,0.,.9],co[2:]),
                  'return':weights3(n,[(1.-pi)*.99,.01,.99*pi],co[2:]),
                  'three':weights3(y[0],[.25,.50,.25],y[1:]),
                  'rare':weights3(y[0],[.005,.99,.005],y[1:])}
            for k,x in opts.items():
                run=dict(law=h.shape,t=t,kind=k)
                v,meta=start(par,tab,x,0,0,horizon,times)
                assert np.min(v)>=0. and np.all(np.isfinite(v))
                u=x.copy();err=0.
                for j in range(1000):
                    if j in (0,1,5,100):err=max(err,max(abs(u-v[np.where(times==j)[0][0],:19])))
                    u=resident(a,u,tab,cap)[0]
                err=max(err,abs(u-v[np.where(times==1000)[0][0],:19]).max())
                assert err<1.e-10
                f=fmt(v[-1])
                checks.append(dict(**run,**f,target=pi,updates=horizon,steps_audit=j+1,work=int(meta[4]),err=err,
                      frequency_error=abs(f['hi']-pi) if k.endswith('start') else np.nan,
                      state_error=max(abs(np.r_[v[-1,0],v[-1,2:19]]-co)) if k.endswith('start') else np.nan))
                for e,p in zip(times,v):
                    histories.append(dict(**run,step=e,**fmt(p),food_small=sum(p[3:11]),food_large=sum(p[11:19]),
                        prev_left=p[19],prev_mid=p[20],prev_right=p[21]))
                snapshots.append(v)
    q=pd.DataFrame(checks)
    q.to_csv(AQ/'end.csv',index=False)
    pd.DataFrame(histories).to_csv(AQ/'paths.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    np.savez_compressed(AQ/'full.npz',**{'path_%d'%i:v for i,v in enumerate(snapshots)})
    print(q.pivot(index=['t','kind'],columns='law',values='middle').round(8).to_string())
    print(q[['err','frequency_error','state_error']].max(),flush=True)
def allocation(scale,tot):
    v=np.array([.25,.5,.25])*round(scale*tot)
    z=np.floor(v).astype(int)
    rest=int(round(scale*tot)-sum(z));z[np.argsort(z-v,kind='stable')[:rest]]+=1
    assert z.sum()==round(scale*tot)
    return z
def job(args):
    case,t,h,scale,par,tab,x,first=args
    steps=int(round(200./(t*t)))
    records=[]
    for i in range(first,first+16):
        key=make_seed(SEED,case,i)
        _,m=start(par,tab,x,scale,key,steps)
        loss,dead,stop,mask,work,L,M,R=map(int,m)
        rec=dict(case=case,t=t,law=h.shape,scale=scale,rep=i,seed=key,steps=steps,first=loss,loss_mask=dead,
               stop=stop,mask=mask,work=work,left=L,mid=M,right=R,first_mid=int(dead==2),also_first=int(dead&2>0),
               tie=int(dead in [3,5,6,7]),no_loss=int(dead==0),mid_absent=int(M==0),mid_only=int(mask==2),fix=int(mask in (1,2,4)),
               empty=int(mask==0),all_present=int(mask==7),both_outside=int(mask&5==5))
        assert (L>0)+2*(M>0)+4*(R>0)==mask
        assert (mask&dead)==0
        records.append(rec)
    return records
def runs():
    a=spec();z,y,cap=anchor(a)
    par=setup(a,cap)
    tasks=[];k=0;backend()
    for scale in (100,1000,10000,100000,1000000):
        x=np.r_[allocation(scale,y[0])/float(scale),y[1:]]
        for t in [.05,.10]:
            for h in HS:
                tab=spread(a,h,[-t,0.,t])
                for first in range(0,256,16):tasks.append((k,t,h,scale,par,tab,x,first))
                k+=1
    start0=perf_counter();workers=int(os.getenv('APEX_JOBS',4))
    with ThreadPoolExecutor(workers) as pool:
        for i,items in enumerate(pool.map(job,tasks),1):
            dump(AQ/f'group_{i:03d}.csv',items)
            if i%24==0:print(i,len(tasks),round(perf_counter()-start0,1),flush=True)
    v=pd.concat([pd.read_csv(AQ/f'group_{i:03d}.csv',dtype={'seed':str}) for i in range(1,len(tasks)+1)],ignore_index=True)
    v.to_csv(AQ/'finite.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    assert len(v)==5120 and v.seed.nunique()==5120
    gr=v.groupby(['t','scale','law'])
    freq=['first_mid','also_first','tie','no_loss','mid_absent','mid_only','fix','empty','all_present','both_outside']
    t=gr[freq].mean()
    for col in freq:t[col+'_se']=np.sqrt(t[col]*(1.-t[col])/256.)
    t['n']=gr.size();t['updates']=gr.stop.sum();t['work']=gr.work.sum()
    t.to_csv(AQ/'summary.csv')
    q=t[['first_mid','mid_absent','mid_only','both_outside','all_present']].unstack('law')
    print(q.round(4).to_string())
    d=pd.read_csv(AQ/'end.csv')
    a=d.query("kind=='return' and t==.05").set_index('law')
    z=dict(workers=workers,elapsed=perf_counter()-start0,replicates=len(v),updates=int(v.stop.sum()),work=int(v.work.sum()),
             deterministic_updates=int(d.updates.sum()),deterministic_trajectories=len(d),deterministic_work=int(d.work.sum()),first_tie=int(v.tie.sum()),extinction=int(v['empty'].sum()),
             AQ1=bool(d[d.t>=.05].frequency_error.max()<.0001),AQ2=bool(a.loc['low','middle']>.95 and a.loc['high','middle']<.001),
             AQ3small=bool(max(abs((q.first_mid.high-q.first_mid.low).xs(100,level='scale')))<.15),
             AQ3large=bool(min((q.mid_absent.high-q.mid_absent.low).xs(1000000,level='scale'))>.50))
    put(AQ/'status.json',z)
    print(z)
if __name__=='__main__':
    AQ.mkdir(exist_ok=True)
    exact()
    if 'test' not in sys.argv:runs()
