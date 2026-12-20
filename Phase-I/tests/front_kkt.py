"""Replay every reduced and full active-set solve saved in the free-release experiments."""
import box_kkt as kk
from box_kkt import *
BASE=RES/'frontal'
# The frozen solver audit expects another directory convention and metadata filename.
def verify_trial(arg):
    bucket,source=arg
    p=BASE/bucket/source
    m={**readj(p/'audit.json'),'matrix':True}
    if not m['repairs']:return []
    log=readtab(p/'box.csv')
    assert len(log)==m['repairs']
    raw=io.BytesIO(gzip.decompress((p/'events.bin.gz').read_bytes()))
    full=io.BytesIO(gzip.decompress((p/'systems.bin.gz').read_bytes()))if m['matrix']else None
    rows=[]
    for i,e in enumerate(log):
        k=int(get(raw,1,'<i4')[0]);n=int(e['n']);assert k==int(e['k'])
        z=get(raw,k*(k+1)).reshape(k,k+1)
        K=z[:,:k];d=z[:,-1];l,h,previous,u=get(raw,4*k).reshape(4,k)
        old=equilibrium(K,d,previous,l,h)
        new=equilibrium(K,d,u,l,h)
        err=abs(old-float(e['native']))
        a,raw_bvls,moves=independent(K,d,l,h,True)
        other=equilibrium(K,d,a,l,h)
        delta=rel(a,u);asym=rel(K,K.T)
        sd=sk=free=bounds=0.
        if full:sk,sd,free,bounds=full_check(full,n,k,K,d,l,h,previous,u)
        r=dict(path=source,number=i,n=n,k=k,phase=int(e['phase']),before=old,fixed=new,err_native=err,bvls=other,
          delta=delta,symmetry=asym,bvls_initial=raw_bvls,released=moves,full=int(full is not None),K=sk,b=sd,free=free,frozen=bounds)
        assert np.isfinite([delta,new,other,old,bounds,sk,sd,free]).all(),r
        rows.append(r)
    assert not raw.read(1) and (not full or not full.read(1))
    return rows

def inspect_all(stages):
    fn=verify_trial
    for stage in stages:
        names=readtab(BASE/(stage+'.csv'))
        jobs=[(stage,q['id'])for q in names if int(q['repairs'])]
        with ThreadPoolExecutor(2)as pool:rows=[r for a in pool.map(fn,jobs)for r in a]
        assert len(rows)==sum(int(q['repairs'])for q in names)
        assert all(q['full']for q in rows)
        stat=desc(rows)
        print(stage,len(rows),stat,flush=True)
        if rows:table(BASE/'audit'/(stage+'_KKT.csv'),rows)
        writej(BASE/'audit'/(stage+'.json'),dict(stage=stage,records=len(names),solves=len(rows),maxima=stat))
def desc(rows):
    q={k:max((r[k]for r in rows),default=0.)for k in ['before','fixed','err_native','bvls','delta','symmetry','K','b','free','frozen']}
    assert q['fixed']<5.e-11 and q['err_native']<1.e-9 and q['bvls']<1.e-7 and max(q[k]for k in ['delta','symmetry','K','b','free','frozen'])<1.e-6,q
    return q
if __name__=='__main__':inspect_all(sys.argv[1:]or sorted(d.name for d in BASE.iterdir()if d.is_dir()and (BASE/(d.name+'.csv')).exists()))