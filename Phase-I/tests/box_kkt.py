"""A second algorithm on the exact box systems collected when the native LCP aborted.
Use Cholesky + bounded-variable least squares, never the simulator's Newton matrices.
"""
import sys,os,io,gzip,warnings,argparse,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
import scipy.linalg as la
from scipy.optimize import lsq_linear
from concurrent.futures import ThreadPoolExecutor
OUT=RES/'solver_review'
def norm(x):return np.max(np.abs(x),initial=0.)
def rel(x,y):return norm(x-y)/max(1.,norm(y))
def get(h,n,d='<f8'):
    buf=h.read(int(n)*np.dtype(d).itemsize)
    a=np.frombuffer(buf,d)
    assert len(a)==n
    return a
def equilibrium(K,d,a,l,h):
    return norm(a-np.clip(a-(K@a-d)/np.diag(K),l,h))/max(1.,norm(a))
def independent(K,d,l,h,details=False):
    # Because rows with l == h are fixed, remove their columns before BVLS.
    u=np.zeros(len(d));eq=l==h;u[eq]=l[eq];free=~eq
    if not np.any(free):return (u,0.,0) if details else u
    mat=(K+K.T)/2
    R=la.cholesky(mat[np.ix_(free,free)],lower=False,check_finite=False)
    rhs=la.solve_triangular(R,(d-mat@u)[free],trans='T',check_finite=False)
    res=lsq_linear(R,rhs,bounds=(l[free],h[free]),method='bvls',tol=2.e-13,max_iter=400)
    u[free]=res.x
    # BVLS can satisfy relative cost termination before satisfying the physical residual.
    # Refine by a primal feasible active-set method with explicit KKT releases.
    first=equilibrium(K,d,u,l,h)
    moves=0
    if first>2.e-13:
        status=np.zeros(len(u),np.int8)
        status[free]=res.active_mask
        status[eq]=2
        for move in range(256):
            if equilibrium(K,d,u,l,h)<=2.e-13:break
            moves+=1
            J=(status==0)
            goal=u.copy()
            if np.any(J):
                z=d[J]-mat[np.ix_(J,~J)]@u[~J]
                goal[J]=la.solve(mat[np.ix_(J,J)],z,assume_a='pos',check_finite=False)
            hits=np.flatnonzero(J&((goal<l)|(goal>h)))
            if len(hits):
                dst=np.where(goal[hits]<l[hits],l[hits],h[hits])
                alpha=(dst-u[hits])/(goal[hits]-u[hits])
                j=alpha.argmin();ix=hits[j]
                u=np.clip(u+np.clip(alpha[j],0.,1.)*(goal-u),l,h)
                status[ix]=-1 if goal[ix]<l[ix]else 1
                u[ix]=dst[j]
                continue
            u=goal
            ratio=(mat@u-d)/np.diag(mat)
            violate=np.where((~eq)&(~J),status*ratio,0.)
            # Positive gradient at the upper bound or negative at the lower.
            if violate.max()<=1.e-14:break
            status[violate.argmax()]=0
    return (u,first,moves) if details else u
def full_check(full,n,k,K,d,l,h,old,x):
    assert get(full,1,'<i4')[0]==n
    A=np.zeros((n,n));A[np.tril_indices(n)]=get(full,n*(n+1)//2)
    A=A+A.T-np.diag(np.diag(A))
    b,sol=get(full,2*n).reshape(n,2).T
    indices=get(full,n,'<i4')
    bounds=get(full,2*n).reshape(n,2);frozen=get(full,2*n).reshape(n,2)
    previous,stage=get(full,2*n).reshape(2,n)
    f=(frozen[:,0]<-1.e60)&(frozen[:,1]>1.e60);j=~f
    assert j.sum()==k and np.array_equal(frozen[j],np.stack((l,h),axis=1))
    assert np.array_equal(sol[j],x) and np.array_equal(previous[j],old)
    assert np.array_equal(frozen[indices<0],bounds[indices<0])
    M=A[np.ix_(j,f)]
    Z=la.solve(A[np.ix_(f,f)],np.c_[M.T,b[f]],assume_a='pos',check_finite=False)
    calc=np.c_[A[np.ix_(j,j)],b[j]]-M@Z
    sk=rel(calc[:,:k],K);sd=rel(calc[:,-1],d)
    p=indices>=0
    load=0.
    if p.any():
        back=calc[:,:k];rhs=calc[:,-1]
        lo=l.copy();hi=h.copy();lo[p[j]]=0.;hi[p[j]]=0.
        y=np.zeros(n);y[j]=independent(back,rhs,lo,hi)
        F=abs(bounds[p,1]*y[indices[p]])
        load=rel(F,frozen[p,1])
    q=rel(Z[:,-1]-Z[:,:k]@x,sol[f])
    return sk,sd,q,load
def trial(arg):
    bucket,source=arg
    p=OUT/bucket/source
    m=readj(p/'meta.json')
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
def execute(phase,partial=False):
    t=time.perf_counter()
    bucket='passive'if phase=='passive'else'replay'
    p=OUT/(phase+'_protocol.json')
    jobs=readj(p)['jobs']
    if partial:jobs=[r for r in jobs if (OUT/bucket/r['origin']/'meta.json').exists()][:180]
    items=[(bucket,v['origin'])for v in jobs]
    with ThreadPoolExecutor(3)as pool:rows=[r for a in pool.map(trial,items)for r in a]
    q={k:max(z[k] for z in rows)for k in ['n','k','before','fixed','err_native','bvls','bvls_initial','released','delta','symmetry','K','b','free','frozen']}
    summary=dict(n=len(rows),full=sum(r['full']for r in rows),files=len(items),early=sum(r['phase']==0 for r in rows),
                 refined=sum(r['released']>0 for r in rows),above=sum(r['before']>1.e-6 for r in rows),median_old=np.median([r['before']for r in rows]),seconds=time.perf_counter()-t,max=q)
    print(phase,summary,flush=True)
    if not partial:
        assert summary['n']==readj(OUT/(phase+'_stats.json'))['retries']
        table(OUT/(phase+'_independent.csv'),rows)
        writej(OUT/(phase+'_independent.json'),summary)
    assert q['fixed']<5.e-11 and q['err_native']<1.e-9 and q['bvls']<1.e-7 and max(q[k]for k in ['delta','symmetry','K','b','free','frozen'])<1.e-6,q
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',nargs='+');a.add_argument('--partial',action='store_true')
    r=a.parse_args()
    for ph in r.phase:execute(ph,r.partial)
