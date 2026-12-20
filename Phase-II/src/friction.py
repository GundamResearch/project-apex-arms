"""BS1. Convert 3-D symmetric point contacts to planar positive-span thresholds."""
from wrench_data import *
from moments import source,cpu,gpu,cp,ct,ptr
RATIOS=[.25,.5,1.,2.,4.]
def mu_from_sine(s):
    return s/np.sqrt(np.maximum(1.e-24,(1-s)*(1+s)))
def sine(mu):return mu/np.hypot(1.,mu)
def planar(u):return u[...,[0,2]]
def analytic(x,n):
    d=planar(x[:,1]-x[:,0])
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    margin=[]
    for v in [d,-d]:
        c=planar(n[:,:2]);p=np.stack([v,-v],axis=1)
        # sin(angle at best transverse component), with a stable cross product.
        comp=abs(c[:,:,0]*p[:,:,1]-c[:,:,1]*p[:,:,0])
        threshold=np.where((c*p).sum(2)>0,comp,np.linalg.norm(c,axis=2))
        margin.append(np.max(threshold,axis=1))
    return np.minimum(*margin)
@lru_cache(maxsize=2)
def solver(device):
    text=source(('wrench.h',),False)
    if device:return gpu(text,['pressure_bound'])[0]
    lib=cpu(text);lib.pressure_bound.restype=None
    return lib.pressure_bound
def solve(pos,normal,count=3,steps=37,ratio=1.,tol=1.e-10,device=True):
    f=solver(device);n=len(pos)
    q=np.array([count,steps,ratio,tol],dtype='d')
    x=np.ascontiguousarray(pos,dtype='d');v=np.ascontiguousarray(normal,dtype='d')
    assert x.shape==v.shape==(n,3,3) and count in (2,3)
    if device:
        z=cp.empty((n,2))
        f(((n+127)//128,),(128,),(cp.asarray(x),cp.asarray(v),cp.asarray(q),z,np.int32(n)))
        return z.get()
    z=np.empty((n,2))
    f(ptr(x),ptr(v),ptr(q),ptr(z),ct.c_int(n))
    return z
def first():
    df,z=database()
    x=z['coordinates'];a=z['inward']
    s=analytic(x,a)
    t=perf_counter();j=solve(x,a,2);k=solve(x,a)
    dt=perf_counter()-t
    h=solve(x[::11],a[::11],device=False)
    print('2 pairs',abs(j[:,1]-s).max(),'cpu',abs(h-k[::11]).max(),'seconds',dt)
    print('excess',np.max(k[:,1]-j[:,1]),np.sum(k[:,1]>j[:,1]+1.e-7))
    print('quantiles',np.quantile(np.stack([mu_from_sine(s),mu_from_sine(k[:,1])]),[0,.05,.25,.50,.75,.95,1.],axis=1))
if __name__=='__main__':first()


def track():
    d,z=database()
    x=z['coordinates'];u=z['inward']
    reference=analytic(x,u)
    t0=perf_counter()
    with Meter(.25) as log:
        log.active='threshold'
        results=[]
        for ratio in RATIOS:
            results.append(solve(x,u,3,39,ratio))
        j=solve(x,u,2,39)
        d0=solve(x,u,3,39,1.,1.e-12)
        alt=solve(x,u,3,39,1.,1.e-8)
        strips=np.stack(results,axis=1)
        b=strips[:,2]
        dur=perf_counter()-t0
        log.active='CPU'
        k=solve(x,u,3,39,1.,device=False)
    crit=np.c_[mu_from_sine(reference),mu_from_sine(b.mean(1))]
    assert max(abs(j.mean(1)-reference))<1.e-8
    assert np.max(np.diff(strips[:,:,1],axis=1))<=1.e-8
    assert np.max(crit[:,1]-crit[:,0])<1.e-8
    np.testing.assert_allclose(b,k,rtol=0,atol=1.e-9)
    out=WSET/'thresholds.npz'
    record=dict(n=len(x),source=sha(WSET/'points.npz'),ratios=RATIOS,steps=39,metric='sine except critical is coefficient',gpu_s=dur,
      two_pair=float(abs(j.mean(1)-reference).max()),cpu=float(abs(k-b).max()),
      spread=float(np.max(abs(alt-d0))),device=log.stats())
    checkpointer(out,record,dict(critical=crit,teeth=j,ratios=strips,small=d0,large=alt))
    print({k:v for k,v in record.items() if k!='device'})
    d['jaw_mu']=crit[:,0];d['both_mu']=crit[:,1]
    d['ratio']=crit[:,1]/crit[:,0]
    for j,ratio in enumerate(RATIOS):d['relative_'+str(ratio)]=mu_from_sine(strips[:,j].mean(1))
    d.to_csv(WSET/'coefficients.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
