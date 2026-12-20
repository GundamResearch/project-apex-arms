"""BA convergence, independent FP64, wall times and query checks."""
from reach_cuda import *
import ctypes as C
from native import build,has_simd
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import qmc
import platform
@lru_cache(maxsize=None)
def ref(vec):
    lib=C.CDLL(str(build(vec,ROOT/'src/reach_ref.c')))
    lib.field.argtypes=[C.c_void_p]*4+[C.c_double]+[C.c_int]*5+[C.c_void_p]
    lib.field.restype=None
    return lib
def cpu(name,r,L,res,workers,vec,grid=DEF_GRID):
    lib=ref(vec)
    theta=angles(r,res,name)
    _,_,z,b,x=grid
    s=np.r_[x[0],b[0],z[0],x[1]-x[0],b[1]-b[0],z[1]-z[0],WINDOW]
    h=hull(name);p=geom(name)
    a=[np.ascontiguousarray(q,np.float64) for q in (p,theta,h,s)]
    v=np.zeros((len(L),len(z),len(b),len(x)))
    def f(j):lib.field(*(b.ctypes.data for b in a),L[j],len(theta),len(h),len(x),len(b),len(z),v[j].ctypes.data)
    if workers==1:
        for j in range(len(L)):f(j)
    else:
        with ThreadPoolExecutor(workers) as pool:list(pool.map(f,range(len(L))))
    return v
def bench():
    FIELDS.mkdir(parents=True,exist_ok=True)
    L=DEF_GRID[0]
    res=(39,45,23)
    comp=[]
    ref(False);ref(has_simd());kernel(True);kernel(False)
    calc('basis',1.,[1],(4,4,4));sync()
    for tag,f in [('CPU_serial',lambda:cpu('basis',1,L,res,1,False)),('CPU_parallel',lambda:cpu('basis',1,L,res,10,has_simd())),
                  ('CUDA_fp64',lambda:calc('basis',1,L,res,wide=True)[0]),('CUDA_fp32',lambda:calc('basis',1,L,res)[0])]:
        durations=[]
        for j in range(5 if tag!='CPU_serial' else 3):
            t=time.perf_counter();u=f();durations.append(time.perf_counter()-t)
        if not comp:v=u
        delta=abs(v-u)
        med=float(np.median(durations))
        row=dict(tag=tag,median_s=med,min_s=min(durations),max_s=max(durations),reps=len(durations),targets=v.size,
                placements=int(len(L)*np.prod(res)),max_abs=delta.max(),mean_abs=delta.mean(),
                vs_serial=comp[0]['median_s']/med if comp else 1.,nonzero=int((u>0).sum()),threads=10 if tag=='CPU_parallel' else (1 if tag=='CPU_serial' else 0))
        comp.append(row);print(row,flush=True)
    dump(FIELDS/'benchmark.csv',comp)
    return comp
def check():
    # 4 full grids at off-grid combinations against fp64 plus independent target checks.
    seed=167520
    rows=[];pairs=[];errors=[];angles_rows=[]
    rng=np.random.default_rng(seed)
    for name in TYPE:
        for L,R in [(1,1),(.52,.65),(1.732,1.824),(2.17,1.876)]:
            res=(25,27,13);a=angles(R,res,name)
            u=pose(a,L,name)
            block,v=calc(name,R,L,res,return_pose=True)
            wide,w=calc(name,R,L,res,wide=True,return_pose=True)
            q=np.argwhere(wide[0]>.02)
            pts=q[rng.integers(0,len(q),128)]
            target=np.stack([s[j] for s,j in zip(DEF_GRID[2:],pts.T)],1)[:,::-1]
            value=direct(u,target)
            errors.append(dict(name=name,L=L,R=R,clear=(u[:,3]>0).mean(),
                xyz32=abs(u[:,:3]-v[0,:,:3]).max(),gain32=abs(abs(u[:,3])-abs(v[0,:,3])).max(),
                xyz64=abs(u[:,:3]-w[0,:,:3]).max(),gain64=abs(abs(u[:,3])-abs(w[0,:,3])).max(),
                mask32=(u[:,3]*v[0,:,3]<0).sum(),mask64=(u[:,3]*w[0,:,3]<0).sum(),
                grid32=max(abs(value-block[0][tuple(pts.T)])),grid64=max(abs(value-wide[0][tuple(pts.T)]))))
        print('spot',name,flush=True)
        g,v=load(name)
        for i,L in enumerate(g[0]):
            for j,R in enumerate(g[1]):
                q=v[i,j];n=np.where(q>.2)
                rows.append(dict(name=name,L=L,R=R,n=int(len(n[0])),volume_weighted=float(q.sum(dtype=float)*.04**3),
                    volume_above02=len(n[0])*.04**3,x_max02=g[4][n[2]].max(),width_min02=g[3][n[1]].min(),width_max02=g[3][n[1]].max(),
                    drop_min02=g[2][n[0]].min(),drop_max02=g[2][n[0]].max(),native_mean=float(q.mean())))
        for j,R in enumerate([.4,1.,1.5,2.]):
            k=np.argmin(abs(g[1]-R))
            for tag,res in [('coarse',(25,27,13)),('fine',(97,105,49))]:
                y,_=calc(name,R,g[0],res,wide=True)
                err=abs(v[:,k]-y)
                keep=(v[:,k]>0)|(y>0)
                angles_rows.append(dict(name=name,R=R,grid=tag,n=int(np.prod(res)*len(g[0])),
                    max_err=float(err.max()),mae_active=float(err[keep].mean()),q99_active=float(np.quantile(err[keep],.99)),
                    support=int(keep.sum()),changed_02=int(np.sum((y>.2)!=(v[:,k]>.2)))))
        for i in [3,5,8,10,13,15]:
            j=i+5
            for k in [2,6,10,14]:
                # Absolute overlap and mismatch in the explicitly defined domain only.
                a,b=[v[t,k] for t in [i,j]]
                lo=np.minimum(a,b)
                pairs.append(dict(name=name,L0=g[0][i],L1=g[0][j],R=g[1][k],ratio=b.sum()/a.sum(),
                    lost=1-lo.sum()/a.sum(),gained=1-lo.sum()/b.sum(),
                    no_long_contact=((a>.2)&(b==0)).sum()/np.sum(a>.2)))
    dump(FIELDS/'geometry.csv',rows)
    dump(FIELDS/'force_checks.csv',errors)
    dump(FIELDS/'convergence.csv',angles_rows)
    dump(FIELDS/'overlap.csv',pairs)
    print('worst', {k:float(max(r[k] for r in errors)) for k in list(errors[0])[4:]},flush=True)
def random_targets():
    # Reliably compute the discretization error near occupied geometry,
    # together with an unbiased but sparsely occupied box.
    rows=[]
    s=qmc.Sobol(d=3,scramble=True,seed=934822).random_base2(6)
    rng=np.random.default_rng(8357203)
    for name in TYPE:
        errors=[];U=[]
        for i,(qu,qv,qangle) in enumerate(s):
            L=.55+qu*1.74;R=.46+qv*1.49
            G=angles(R,(31,39,19),name)
            T=pose(G,L,name)
            T=T[T[:,3]>0]
            sites=T[rng.integers(0,len(T),32),:3]+rng.uniform(-1.1,1.1,(32,3))*WINDOW
            sites=np.concatenate((sites,rng.uniform([0,.04,-.4],[2.16,1.48,1.6],(32,3))))
            ok=np.all((sites>=[0,.04,-.4])&(sites<=[2.16,1.48,1.6]),1)
            ids=np.flatnonzero(ok);sites=sites[ids]
            target=np.column_stack([np.tile([L,R],(len(sites),1)),sites[:,::-1]])
            D=at(name,target)
            E=direct(T,sites)
            errors.extend(abs(D-E));U.extend(ids<32)
        e=np.array(errors);near=np.array(U)
        for k in [False,True]:
            t=e[near==k]
            rows.append(dict(name=name,sample='near' if k else 'uniform',n=t.size,mae=np.mean(t),q50=np.median(t),q95=np.quantile(t,.95),
                        q99=np.quantile(t,.99),max_abs=np.max(t)))
        print('off_grid',rows[-1],flush=True)
    dump(FIELDS/'interpolation.csv',rows)
if __name__=='__main__':
    bench()
    check()
    random_targets()