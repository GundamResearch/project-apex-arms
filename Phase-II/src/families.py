"""AY. Arrival in a responsive resident community via state-dependent sampling."""
from access import *
from three_types import setup,arr,compiled,make_seed
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import binom
import ctypes as C
AY=OUT/'families'
FSEED=164891348
ROUTES={'low':(0,'leg',0.),'high':(1,'leg',0.),'leg':(0,'leg',.02),'head':(0,'head',.02)}
SCALES=(0,10000,100000,1000000,10000000)
FIELDS=['reason','finish','peak','when','work','log_ratio','largest_change','terminal','resident','min_resident','target','max_including_end']
@lru_cache(None)
def dll():
    h=compiled('family',['draws.h','family.c'],False)
    h.many_families.argtypes=[C.c_void_p]*10
    h.many_families.restype=C.c_int
    h.test_transition.argtypes=[C.c_int,C.c_int,C.c_uint64]+[C.c_void_p]*3
    h.test_transition.restype=C.c_int
    return h
@lru_cache(None)
def ref():
    a=spec();z,y,cap=anchor(a)
    return a,z,y,cap
@lru_cache(None)
def case(name,J=60,rate=.01):
    a,z,y,cap=ref()
    i,k,theta=ROUTES[name];law=HS[i]
    p=setup(a,cap)
    tt=route(np.linspace(0.,D,61)[:J+1],theta,k)
    v=law.full(a,tt)[:,:2*a.n+2]
    s=lineage(a,law,y,cap)(tt)
    u=hit(s[1:-1],rate,True)[0]
    return tuple(map(arr,[p,v,y,np.exp(s),np.r_[0.,np.full(J-1,rate),0.],np.r_[0.,u,1.]]))
def run(name,K,seeds,J=60,rate=.01,T=40000,cap=0,weighted=True,every=0):
    ns=np.ascontiguousarray(seeds,dtype=np.uint64)
    par,tab,y,r,mu,u=case(name,J,rate)
    assert tab.shape==(J+1,34) and len(y)==17 and len(par)==96
    dims=np.array([J,K,cap or K or 10000000,T,int(weighted),len(ns),every],np.int32)
    if every:assert len(ns)==1
    trace=np.zeros((1+(T//every if every else 0),J+1))
    out=np.zeros((len(ns),len(FIELDS)))
    ret=dll().many_families(*(m.ctypes.data for m in (dims,ns,par,tab,y,r,mu,u,out,trace)))
    if ret:raise ArithmeticError(('AY',ret,name,K,J,rate))
    assert np.isfinite(out).all() and np.all(out[:,1]>0.) and np.array_equal(out[:,0]==1,out[:,10]>0.)
    if weighted:
        assert not np.any(out[:,0]==3.)
        if not K:assert abs(out[:,5]).max()<2.e-8 and out[:,6].max()<2.e-13
    return out,trace[:1+int(out[0,1])//every] if every else None
def check_one(n=160000):
    test=[([.18,.235,.15],[2.e-13,4.e-13,1.e-12]),([.5,.8,.3],[.012,.15,.3]),([4.,2.,.3],[.05,.7,1.]),
          ([20.,14.,33.],[.03,.011,.6]),([15.,3.,.02],[.0002,.01,1.])]
    rows=[]
    for j,(m,p) in enumerate(test):
        a,u=map(arr,(np.r_[0.,m],np.r_[0.,p]));v=np.zeros((n,4))
        r=dll().test_transition(3,n,make_seed(FSEED,99,j),a.ctypes.data,u.ctypes.data,v.ctypes.data)
        assert not r and (v.sum(1)>0).all()
        S=a@u;h=-np.expm1(-S)
        first=a*(1.+u*np.exp(-S)/h)
        second=a*a*(1.+u*(2.-u)*np.exp(-S)/h)
        var=second+first-first**2
        emp=v.mean(0)
        for i in range(1,4):
            p0=np.exp(-a[i])*(-np.expm1(-(S-a[i]*u[i])))/h
            row=dict(test=j,cell=i,n=n,rate=S,theory=first[i],mean=emp[i],var=var[i],var_obs=v[:,i].var(),zero=p0,
               zero_obs=np.mean(v[:,i]==0.),z=(emp[i]-first[i])/math.sqrt(var[i]/n))
            rows.append(row)
    a=pd.DataFrame(rows)
    a.to_csv(AY/'transition.csv',index=False)
    assert a.z.abs().max()<6 and (a.zero-a.zero_obs).abs().max()<.008
    print('transition',a.z.abs().max(),flush=True)
def simulation(args):
    id,name,K,J,rate,T,limit,tilt,rep,n=args
    seeds=np.random.default_rng(make_seed(FSEED,id,rep)).bit_generator.random_raw(n)
    out,_=run(name,K,seeds,J,rate,T,limit,tilt)
    if J==60:
        return (id,rep,seeds,out)
    q=(out[:,0]==1.)
    value=q*np.exp(out[:,5])*(case(name,J,rate)[-1][1] if tilt else 1.)
    return (id,rep,np.array([len(out),q.sum(),out[:,1].sum(),out[:,4].sum(),value.sum(),np.sum((value-value.mean())**2),0.]))
def short():
    tasks=[];settings=[]
    for name in ['low','leg']:
        for K in (0,2000):
            for tilt in (False,True):
                tag=len(settings)
                rate=.08;J=5;t=1200
                size=16384 if tilt else 262144
                settings.append(dict(case=tag,route=name,K=K,proposal=int(tilt),n=size))
                for rep in range(0,size,1024 if tilt else 8192):
                    tasks.append((tag,name,K,J,rate,t,5000,tilt,rep,1024 if tilt else 8192))
    total=np.zeros((len(settings),7))
    with ThreadPoolExecutor(int(os.getenv('APEX_JOBS',4))) as pool:
        for i,rep,b in pool.map(simulation,tasks):
            # Stable aggregation for a nearly constant likelihood ratio.
            old=total[i];a=old[0];n=b[0]
            if a>0:old[5]+=(old[4]/a-b[4]/n)**2*a*n/(a+n)
            total[i]+=b
    for q,item in zip(settings,total):
        n,h,t,work,sm,ss,third=item
        assert q['n']==n
        q.update(hits=int(h),updates=int(t),work=int(work),estimate=sm/n,se=math.sqrt(ss/(n*(n-1))))
    for i in range(0,len(settings),2):
        u,v=settings[i:i+2]
        z=(u['estimate']-v['estimate'])/np.hypot(u['se'],v['se']);u['z']=z;v['z']=z
        assert abs(z)<5
    dump(AY/'direct.csv',settings)
    print(pd.DataFrame(settings).round(6).to_string(index=False),flush=True)
def plans():
    return [(name,K) for name in ROUTES for K in SCALES]
def tests():
    AY.mkdir(parents=True,exist_ok=True)
    dll()
    for name in ROUTES:case(name,5,.08);case(name)
    t0=perf_counter()
    check_one();short()
    put(AY/'check_time.json',dict(seconds=perf_counter()-t0))
def main():
    tests()
    if 'test' in sys.argv:return
    tasks=[]
    for i,(name,K) in enumerate(plans()):
        for j in range(0,1024,16):tasks.append((i,name,K,60,.01,40000,0,True,j,16))
    jobs=int(os.getenv('APEX_JOBS',4))
    t0=perf_counter()
    work=Path(os.environ.get('APEX_WORK',OUT/'build'))/('ay_'+sha(__file__)[:10]+'_'+sha(ROOT/'src'/'family.c')[:10])
    work.mkdir(exist_ok=True,parents=True)
    def job(i):
        fn=work/('run_%04d.npz'%i)
        if fn.exists():return
        tag,j,ids,values=simulation(tasks[i])
        p=fn.with_suffix('.tmp.npz')
        np.savez_compressed(p,case=tag,first=j,seeds=ids,stats=values)
        p.replace(fn)
    with ThreadPoolExecutor(jobs) as pool:
        for i,_ in enumerate(pool.map(job,range(len(tasks))),1):
            if i%16==0:print(i,len(tasks),round(perf_counter()-t0,1),flush=True)
    seeds=[];values=[]
    for i,t in enumerate(tasks):
        with np.load(work/('run_%04d.npz'%i)) as z:
            assert t[0]==z['case'] and t[-2]==z['first']
            seeds.extend(z['seeds']);values.append(z['stats'])
    assert len(seeds)==len(set(seeds))==20480
    x=np.concatenate(values)
    np.savez_compressed(AY/'records.npz',seeds=np.array(seeds).reshape(-1,1024),data=x.reshape(len(plans()),1024,-1))
    put(AY/'clock.json',dict(seconds=perf_counter()-t0,jobs=jobs,master_seed=FSEED,fields=FIELDS,plans=plans(),samples=len(seeds),updates=int(x[:,1].sum()),work=int(x[:,4].sum())))
if __name__=='__main__':main()
