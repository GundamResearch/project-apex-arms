"""BF. Off-grid errors for the object emulator against direct posing and independent plane tests."""
from volume_atlas import *
from moments import source,cpu,gpu,ct,ptr
from regrasp import MASSES,GROUND
from scipy.stats import spearmanr
SEED=981557
def planes(case):
    name,a,c,pad=CONFIG[case]
    f=hull(name);O=geom(name)[0]
    support=np.linalg.norm(f[:,:3]*ell(case),axis=1)
    q=np.stack([f[:,0],-f[:,2],f[:,0]*O[0]+f[:,2]*O[2]+f[:,3]-pad],1)/support[:,None]
    x,h=np.meshgrid(X,H)
    center=np.stack([x,h,np.ones_like(x)],-1)
    chosen=q[np.argmax(center@q.T,axis=2)]
    assert np.max(abs(np.sum(chosen*center,2)-centres(case)[-1]))<5.e-12
    return np.ascontiguousarray(chosen)
@lru_cache
def ker(fp32):
    s=source(('contact.h','volume.h','volume_test.h'),fp32)
    lib=cpu(s);lib.guard_test.restype=None
    k,=gpu(s,['guard_test'])
    return lib,k
def emulator(case,u,fp32=True):
    lib,k=ker(fp32)
    typ=np.float32 if fp32 else np.float64
    v=np.ascontiguousarray(u,dtype=typ)
    p=planes(case).astype(typ)
    z=field(case)[0]
    a=np.empty(len(v),dtype=typ);b=cp.empty(a.shape,dtype=typ)
    lib.guard_test(ptr(v),ptr(a),ct.c_int(len(a)),ptr(z),ptr(p))
    k(((len(a)+127)//128,),(128,),(cp.asarray(v),b,np.int32(len(a)),cp.asarray(z),cp.asarray(p)))
    return a,b.get()
def challenges(case,s,j,power=12):
    # Query the jaw- and standing-ground-compatible region. Vary size and reach continuously.
    q=qmc.Sobol(4,seed=SEED+101*j+s).random_base2(power+2)
    a,_,c=ell(case)
    b=.155*np.exp(q[:,0]*np.log(1.83/.155));gap=1.12+1.35*q[:,1];d=-.38+1.65*q[:,2];u=1.84*q[:,3]-.92
    x=gap-a*b*u;h=d+c*b*np.sqrt(1.-u*u)
    ok=(h+c*b<=GROUND)&(x>=X[0])&(x<=X[-1])&(h>=H[0])&(h<=H[-1])
    return np.column_stack([x[ok],b[ok],h[ok]])[:2**power]
def assess(case,n=16):
    gen=qmc.Sobol(2,seed=SEED).random_base2(4)
    gen=gen*[1.75,1.22]+[.57,.54]
    out=[]
    name=CONFIG[case][0]
    for j,(l,r) in enumerate(gen[:n]):
        xyz=challenges(case,9,j)
        # New poses at the exact off-grid bounds, including both extremes.
        theta=angles(r,(55,61,29),name)
        T=pack(name,l,theta,np.zeros(len(theta),dtype='i4'))
        f=[]
        for i in range(0,len(xyz),512):
            x,b,h=xyz[i:i+512].T
            f.extend(b<=limit(case,x,h))
        ok=np.array(f)
        sol=np.zeros(len(xyz));sol[ok]=accelerated(T,case,l,xyz[ok],True)[:,0,-1]
        x,b,h=xyz.T
        out.append(pd.DataFrame(dict(L=l,R=r,H=h,B=b,X=x,exact=sol,hull=ok,grp=j)))
    q=pd.concat(out,ignore_index=True)
    u=q[['L','R','H','B','X']].values
    y=sample(case,u)
    q['allplanes']=y
    q['interp']=sample(case,u,False)
    for fp in (False,True):
        p,g=emulator(case,u,fp)
        a='32' if fp else '64'
        q['CPU'+a]=p;q['GPU'+a]=g
        assert np.max(abs(p-g))<(1.e-8 if not fp else 1.e-4)
        if not fp:
            assert np.sum((p>0)&(~q.hull))==0
            assert np.all(p<=y+1.e-10)
    q['case']=case
    q.to_csv(BF/(case+'_validation.csv.gz'),index=False,compression=dict(method='gzip',compresslevel=3,mtime=0))
    stats=[]
    for tag,mask in [('all',np.ones(len(q),bool)),('near',np.maximum(q.exact,q.GPU64)>.001),('oldbody',(q.L>.75)&(q.L<1.25))]:
        for rule in ['interp','allplanes','GPU64','GPU32','discount']:
            pred=(np.maximum(q.GPU32-.25,0)/.75 if rule=='discount' else q[rule]).values[mask]
            true=q.exact.values[mask]
            diff=pred-true
            stats.append(dict(case=case,stratum=tag,rule=rule,n=len(true),positive=np.sum(true>0),mean_direct=true.mean(),mean=pred.mean(),
                mean_error=diff.mean(),mae=abs(diff).mean(),e95=np.quantile(abs(diff),.95),e99=np.quantile(abs(diff),.99),
                maximum=abs(diff).max(),spearman=spearmanr(true,pred).statistic,FP20=np.sum((true<=.2)&(pred>.2)),FN20=np.sum((true>.2)&(pred<=.2)),
                n20=(true>.2).sum(),phantom=np.sum((true==0)&(pred>.2)),vanished=np.sum((true>.2)&(pred==0)),
                wrong_plane=np.sum((pred>0)&(~q.hull.values[mask]))))
    return stats
def run():
    stats=[]
    with Meter(.4) as log:
        for case in CONFIG:
            log.active=case
            rows=assess(case)
            stats+=rows;dump(BF/'validation.csv',stats)
            print([d for d in rows if d['stratum']=='all' and d['rule']=='GPU32'],flush=True)
            if log.records:dump(BF/'audit_device.csv',log.records)
if __name__=='__main__':run()