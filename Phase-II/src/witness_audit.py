"""BF5. Compare conservative pose search to dense fresh angles on and off grid."""
from witness import *
from volume_audit import challenges
from scipy.stats import spearmanr
ASSEMBLY=('contact.h','volume.h','witness.h')
@lru_cache(maxsize=2)
def contents(case):
    f=row(case)
    name=CONFIG[case][0]
    assert sha(f)==get(f.with_suffix('.json'))['sha'] and get(f.with_suffix('.json'))['frame']=='midline'
    with np.load(f) as z:grid,pl=z['winner'],z['plane']
    p=certify_bank(name)[0].copy()
    a=80;w=40
    # Use the actual minimum range admitting each sample, finer than the ROM bin.
    top=np.maximum.reduce(np.meshgrid(np.arange(a+1),np.arange(a+1),abs(4*np.arange(w+1)-2*w),indexing='ij')).ravel()
    p[:,10]=top/40.
    ax,_,az=1./ell(case)
    spec=np.array([-geom(name)[0,1],ax,az,max(1.,ax,az)])
    assert p.shape==(269001,12) and grid.shape==SIZES and grid.max()<=len(p)
    return grid,pl,p,spec
def args(case,dt):
    return [np.ascontiguousarray(u,dtype=('i4' if j==0 else dt)) for j,u in enumerate(contents(case))]
@lru_cache(maxsize=2)
def codepair(single):
    s=source(ASSEMBLY+('witness_test.h',),single)
    lib=cpu(s)
    lib.test_proof.restype=None
    k,=gpu(s,['test_proof'])
    return lib,k
def evaluate_bank(case,u,single):
    lib,k=codepair(single)
    dt=np.float32 if single else np.float64
    x=np.ascontiguousarray(u,dtype=dt)
    a=args(case,dt);ans=np.empty(len(x),dt);ix=np.empty(len(x),'i4')
    lib.test_proof(ptr(x),ptr(ans),ptr(ix),ct.c_int(len(x)),*map(ptr,a))
    y=cp.empty(len(x),dtype=dt);best=cp.empty(len(x),dtype='i4')
    k(((len(u)+127)//128,),(128,),(cp.asarray(x),y,best,np.int32(len(u)),*map(cp.asarray,a)))
    return ans,ix,y.get(),best.get()
def independent(case,rows,ids):
    name=CONFIG[case][0]
    theta,_=tiered(name)
    l,r,h,b,x=rows.T
    ids=ids.astype(int)
    chosen=theta[ids]
    low=angles(1.,(2,2,2),name)
    # Joint endpoints are affine functions of ROM.
    origin=angles(0.,(2,2,2),name)[0]
    lo=origin+r[:,None]*(low.min(0)-origin)
    hi=origin+r[:,None]*(low.max(0)-origin)
    assert (chosen>=lo-1.e-6).all() and (chosen<=hi+1.e-6).all()
    t,data=pose(chosen,1.,name,True)
    O=geom(name)[0]
    center=np.stack([x+O[0],b*0,O[2]-h],1)
    pos=[np.broadcast_to(O,(len(x),3))]+[O+(data[k]-O)*l[:,None] for k in ['J','K','D']]
    shoulder,J,K,D=pos
    y=D-center
    dim=ell(case)
    surf=np.linalg.norm(y/dim,axis=1)
    norm=y/dim**2
    norm/=np.linalg.norm(norm,axis=1)[:,None]
    d=K-D
    inward=np.sum(norm*d,1)/np.linalg.norm(d,axis=1)
    test=[-norm[:,1]>=.40-1.e-6,inward>=-.20-1.e-6]
    for u,v,z in [(shoulder,J,.062),(J,K,.047),(K,K+.55*(D-K),.044)]:
        q=(v-u)/dim
        m=(u-center)/dim
        p=np.clip(-np.sum(m*q,axis=1)/np.sum(q*q,axis=1),0.,1.)
        test.append(np.linalg.norm(m+q*p[:,None],axis=1)>=b+z*np.sqrt(l)/dim.min()-1.e-6)
    for j in range(0,len(x),512):
        a=slice(j,j+512)
        assert np.all(limit(case,x[a],h[a])>=b[a]-1.e-6)
    W=np.abs(1-b/surf)*np.linalg.norm(y,axis=1)/allowance(b)
    return np.where(np.logical_and.reduce(test),data['margin']*np.maximum(1-W**2,0.)**2,0.)
def fresh(case):
    # New off-grid sample, including a distinct angle sequence.
    xy=qmc.Sobol(2,seed=193011).random_base2(3)*[1.78,1.5]+[.54,.44]
    name=CONFIG[case][0]
    z=[]
    for j,(l,r) in enumerate(xy):
        v=challenges(case,380012,j)
        theta=angles(r,(91,99,45),name)
        tab=pack(name,l,theta,np.zeros(len(theta),dtype='i4'))
        x,b,h=v.T
        passed=np.concatenate([w[:,1]<=limit(case,w[:,0],w[:,2]) for w in np.array_split(v,8)])
        y=np.zeros(len(v));y[passed]=accelerated(tab,case,l,v[passed],True)[:,0,-1]
        z.append(pd.DataFrame(dict(L=l,R=r,H=h,B=b,X=x,exact=y,hull=passed,grp=j,case=case)))
    return pd.concat(z,ignore_index=True)
def run():
    stats=[]
    with Meter(.30) as log:
        for c in CONFIG:
            log.active=c
            table=pd.read_csv(BF/(c+'_validation.csv.gz'))
            table['lane']='original'
            extra=fresh(c);extra['lane']='fresh'
            u=pd.concat([table,extra],ignore_index=True)
            x=u[['L','R','H','B','X']].values
            for single in (False,True):
                bits=32 if single else 64
                a,ia,b,ib=evaluate_bank(c,x,single)
                pos=b>0;d=independent(c,x[pos],ib[pos])
                e=abs(d-b[pos])
                if e.max()>(.0001 if single else 1.e-8):print('check',c,bits,e.max(),e.argmax(),flush=True)
                u['direct'+str(bits)]=b
                u['pose'+str(bits)]=ib
                for tag,mask in [('original',u.lane=='original'),('fresh',u.lane=='fresh')]:
                    ok=mask.to_numpy()
                    y=b[ok];truth=u.exact.to_numpy()[ok];diff=abs(y-truth);near=np.maximum(y,truth)>.001
                    stats.append(dict(case=c,lane=tag,bits=bits,n=len(y),direct_n=(truth>0).sum(),positive=(y>0).sum(),
                        mean_ref=truth.mean(),mean_y=y.mean(),mean_err=y.mean()-truth.mean(),mae=np.mean(diff),mae_near=diff[near].mean(),
                        phantom=np.sum((truth==0)&(y>.2)),lost=np.sum((truth>.2)&(y==0)),n20=np.sum(truth>.2),
                        FP20=np.sum((truth<=.2)&(y>.2)),FN20=np.sum((truth>.2)&(y<=.2)),spearman=spearmanr(y,truth).statistic,
                        max_abs=np.max(diff),cpu_gpu_max=np.max(abs(a[ok]-y)),cpu_gpu_n=np.sum(abs(a[ok]-y)>1.e-4),
                        max_recheck=e[ok[pos]].max(),false_pose=np.sum(e[ok[pos]]>1.e-4)))
            print(c,[int(v) for v in [pos.sum(),stats[-1]['false_pose'],stats[-1]['phantom'],stats[-1]['lost']]],round(float(stats[-1]['mae_near']),4),flush=True)
            u.to_csv(W/(c+'_held.csv.gz'),index=False,compression=dict(method='gzip',compresslevel=4,mtime=0))
            dump(W/'tests.csv',stats)
            if log.records:dump(W/'audit_device.csv',log.records)
    assert max(a['false_pose'] for a in stats)==0
if __name__=='__main__':run()