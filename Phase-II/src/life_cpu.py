"""BL10. CPU vector implementation with direct sums and no CuPy import.
Compare the release archive by default. --cuda additionally checks every element
against a fresh CUDA evaluation. Intermediate arrays exist only during a job.
"""
from life_sim import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import tempfile,sys
def curve(a,u,f):
    # Independently evaluate the direct printed expression. The design includes
    # a lambda=0 bisection. The linear limit is explicit. Direct expm1 is safe
    # on finite brackets below 700. For larger positive trials use sign reversal.
    out=np.empty((len(a),len(u)),float)
    if np.any(a>=700.):
        ii=a>=700.
        z=a[ii,None]
        out[ii]=f+(1.-f)*(np.exp((u-1.)*z)-1.)/np.expm1(-z)
        out[~ii]=curve(a[~ii],u,f)
        return out
    if np.any(a==0):
        assert np.all(a==0)
        out[:]=1.-(1.-f)*u
        return out
    # Strongly negative lambda makes 1 - ratio lose its significant
    # digits. Compute the tail directly and factor the fixed floor out.
    if np.all(a<=-1.):
        e=np.exp(a)
        out[:]=f+(np.exp(a[:,None]*u)-e[:,None])*((1.-f)/(1.-e))[:,None]
    else:
        out[:]=1.-np.expm1(a[:,None]*u)*((1.-f)/np.expm1(a))[:,None]
        ii=a<=-1.
        if ii.any():out[ii]=curve(a[ii],u,f)
    out[:,-1]=f
    return out
def solve_block(v,n,s,k,f,scale,width):
    dx=np.arange(s,n+1)
    u=(dx-s)/(n-s)
    w=dx/n
    if k==0:b=v[:,None]*np.ones(n-s+1)
    if k==1:b=v[:,None]*(1.-np.power(.001/v[:,None],u))
    if k==2:b=v[:,None]*(1.-u)
    if k==3:
        y=u*np.exp(-(u/.30)**2)
        b=v[:,None]*(y/y.max())
    b*=scale
    l=f*b.sum(1)
    h=b[:,:-1].sum(1)+f*b[:,-1]
    valid=(l<1)&(1<h)
    keep=valid|width
    y=np.zeros((len(v),10))
    y[:,0]=valid;y[:,1]=l
    if not keep.any():return y
    b=b[keep]
    upper=np.full(len(b),1000. if width else 400.)
    lower=np.full(len(b),-999. if width else -400.)
    for _ in range(15 if width else 56):
        shape=.5*(upper+lower)
        prop=curve(shape,w,f)
        bad=np.einsum('ij,ij->i',prop,b)<1
        lower=np.where(bad,shape,lower)
        upper=np.where(bad,upper,shape)
    shape=.5*(upper+lower)
    e=curve(shape,w,f)
    a=e*b
    rate=a.sum(1);raw=a@dx.astype(float)
    y[keep,2]=shape;y[keep,3]=rate;y[keep,4]=raw;y[keep,5]=raw/rate
    y[keep,6]=e@(1./(1.+np.exp(-.55*(dx-16.2))))/e.sum(1)
    return y
def evaluate_cpu(x,n,a,k,w,chunk=2048):
    f,scale,width=LAWS[w]
    amount=np.where(x[:,5]==0,x[:,7],x[:,8]) if a==2 else x[:,7+a]
    grp=(x[:,1]*4+(x[:,6] if k==4 else k)).astype('i4')
    ids=np.argsort(grp,kind='stable')
    y=np.empty((len(x),10))
    top=0
    for code,size in enumerate(np.bincount(grp)):
        for lo in range(top,top+size,chunk):
            ii=ids[lo:min(lo+chunk,top+size)]
            y[ii]=solve_block(amount[ii],n,code//4,code%4,f,scale,bool(width))
        top+=size
    keep=(y[:,0]>0)|bool(width)
    kg=5.+x[keep,0]*y[keep,6]
    rho=10**x[keep,2]/(kg*1000.)**.75
    y[keep,6]=kg;y[keep,7]=rho
    y[keep,8]=rho*x[keep,4]/y[keep,4 if width else 5]
    y[keep,9]=y[keep,8]*x[keep,3]
    assert np.isfinite(y).all()
    return y

@lru_cache(maxsize=2)
def obtain(style):
    return samples() if style=='round' else samples(131072,SEED+20202,style)

def diffs(a,b):
    # a is the CPU reference
    return np.max(abs(a-b)/np.maximum(1.,abs(a)),axis=0)
def cpu_job(j,path,ref):
    age,a,k,w,t=list(design())[j]
    x=obtain(t)
    t0=perf_counter()
    y=evaluate_cpu(x,age,a,k,w)
    elapsed=perf_counter()-t0
    m=measures(y,age,a,k,w,x)
    p=Path(ref)/f'item{j:03d}.json'
    metadata=get(p);record=metadata['row']
    path0=p.with_suffix('.npz')
    assert sha(path0)==metadata['sha']
    with np.load(path0) as store:
        assert np.array_equal(store['x'],x[:256])
        assert np.array_equal(np.packbits(y[:,0]>0),store['feasible'])
        partial=diffs(y[:256],store['y'])
    counts='feasible reported n bad_age bad_normalized'.split()
    assert all(m[name]==record[name] for name in counts)
    delta={h:abs(val-record[h])/max(1.,abs(val)) for h,val in m.items() if not isinstance(val,str)}
    if path is not None:np.save(Path(path)/f'{j}.npy',y)
    return dict(job=j,last=age,model=AEN[a],profile=MODE[k],rule=w,style=t,
       n=len(y),n_root=m['feasible'],reported=m['reported'],cpu=elapsed,
       preview=float(partial.max()),discrepancy=max(delta.values()),field=max(delta,key=delta.get)),m

def run_cpu(gpu=False,workers=1,limit=None,dest=None,ref=None):
    trace=Path(dest or (L/'paired'))
    trace.mkdir(exist_ok=True,parents=True)
    ref=Path(ref or ROOT/'results/life/sensitivity')
    jobs=list(range(len(list(design())))) if limit is None else list(limit)
    # Keep transient full-size vectors bounded by the number of active jobs.
    if gpu:
        from device_log import cp,sync
        cached='';gx=None
    res=[];table=[];tinit=perf_counter()
    with tempfile.TemporaryDirectory(prefix='bl10_') as work,ProcessPoolExecutor(max_workers=workers) as pool:
        for jj in range(0,len(jobs),workers*2):
            pending=[pool.submit(cpu_job,i,work if gpu else None,ref) for i in jobs[jj:jj+workers*2]]
            for done in as_completed(pending):
                r,m=done.result();i=r['job'];t=r['style']
                if gpu:
                    path=Path(work)/f'{i}.npy'
                    y=np.load(path)
                    path.unlink()
                    age,a,k,w,_=list(design())[i]
                    if cached!=t:
                        cached=t;gx=cp.asarray(obtain(t));sync()
                    t0=perf_counter()
                    y1=evaluate(gx,age,a,k,w)
                    r['gpu']=perf_counter()-t0
                    assert np.array_equal(y[:,0],y1[:,0])
                    err=diffs(y,y1)
                    r.update(dict(zip(HEAD,err)))
                    r.update(whole=max(err),arg=HEAD[int(err.argmax())])
                    del y,y1
                else:r.update(whole=None)
                res.append(r);table.append(dict(job=i,**m))
                if len(res)%4==0 or len(res)<=2:
                    print('audit',len(res),len(jobs),i,round(r['cpu'],3),r['discrepancy'],r['whole'],round(perf_counter()-tinit,2),flush=True)
                dump(trace/'checks.csv',sorted(res,key=lambda o:o['job']))
    pd.DataFrame(table).sort_values('job').to_csv(trace/'replay.csv',index=False)
    report=dict(tasks=len(res),n=sum(r['n'] for r in res),matched=sum(r['n'] for r in res) if gpu else 0,
        saved_max=max(r['preview'] for r in res),aggregate_max=max(r['discrepancy'] for r in res),
        columns={k:max(r[k] for r in res) for k in HEAD} if gpu else {},timing=sum(r['cpu'] for r in res),
        workers=workers,seconds=perf_counter()-tinit)
    print(report,flush=True)
    put(trace/'verified.json',report)
    assert max(report['saved_max'],report['aggregate_max'],*report['columns'].values())<1.e-8

if __name__=='__main__':
    pilot='--pilot' in sys.argv
    run_cpu('--cuda' in sys.argv,int(os.getenv('APEX_JOBS','1')),
      [0,22,29,76,113] if pilot else None,os.getenv('APEX_PAIR_DIR') or (L/'pilot_cpu' if pilot else L/'paired'))
