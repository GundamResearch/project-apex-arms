"""Numerical stress on the six-input grid with time-complete chord pruning.
The frequency and radial grids determine the spatial approximation. The time
test uses the same complete discrete grid at all retained and pruned times.
"""
from flex26 import *
from motion24 import filt,LIVE,ThreadPoolExecutor,Meter
from post24 import retrieve
import cupy as cp
LIVE25=OUT/'live25'
@lru_cache(None)
def kernel26():
    p=Path(__file__).with_name('stress26.cu')
    return cp.RawKernel(p.read_text('utf-8'),'field26')
def launch(a,p):
    n,m=len(a),p.shape[1]
    assert p.shape==(8,m) and a.shape==(n,6) and a.dtype==np.float64 and p.dtype==np.float64
    if n==0:return np.empty(0),np.empty(0,dtype=int),0.
    w=cp.asarray(np.ascontiguousarray(a))
    y=cp.empty(n,'f8');i=cp.empty(n,'i4')
    st=cp.cuda.Event();ed=cp.cuda.Event();st.record()
    kernel26()((n,),(256,),(w,p,y,i,np.int32(n),np.int32(m)))
    ed.record();ed.synchronize()
    return y.get(),i.get(),cp.cuda.get_elapsed_time(st,ed)
def direct26(U,F):
    # Independent CPU formula on the same spatial grid.
    s=U[0]+F[:,:2]@U[1:3]
    a=F[:,[2,4,6]]@U[3:]
    b=F[:,[3,5,7]]@U[3:]
    return np.sqrt(s*s+3*(a*a+b*b))
def lipschitz(F):
    c=np.max(abs(F[:,:2]),axis=0)
    h=np.sqrt(3.)*np.max(np.hypot(F[:,2::2],F[:,3::2]),axis=0)
    return np.r_[1.,c,h]*(1.+1.e-12)
def temporal(X,F,stride,verify=False):
    """Sample endpoints then reject an interior time only if its upper
    bound is below the best retained endpoint. Never discard by interpolation
    of the stress alone. Return the winning time and site for every history.
    """
    t0=time.perf_counter()
    n,steps,_=X.shape
    G=cp.asarray(np.ascontiguousarray(F.T))
    L=lipschitz(F)
    it=np.unique(np.r_[np.arange(0,steps,stride),steps-1])
    tEnd=it[-1]
    forGPU=X[:,it,:].reshape(-1,6)
    y,loc,ms=launch(forGPU,G)
    y=y.reshape(n,-1);loc=loc.reshape(n,-1)
    idx=y.argmax(axis=1);best=y[np.arange(n),idx].copy()
    pick=it[idx].copy();ii=loc[np.arange(n),idx].copy()
    survivors=[];nt=0;ceil=np.full(n,-np.inf)
    # All series in the block share a time grid. The last short interval
    # uses its own length, including a one-step interval if needed.
    tt=np.arange(steps)
    left=np.minimum(tt//stride,len(it)-2)
    right=left+1
    rel=(tt-it[left])/(it[right]-it[left])
    check=np.ones(steps,dtype=bool);check[it]=False
    for k in range(n):
        x=X[k]
        c=x[it[left]]
        residual=abs((x-c)-rel[:,None]*(x[it[right]]-c))
        upper=y[k,left]+rel*(y[k,right]-y[k,left])+residual@L+1.e-7
        keep=check&(upper>=best[k])
        chosen=np.flatnonzero(keep)
        survivors.append(chosen)
        nt+=len(chosen)
        ceil[k]=np.max(upper[check&~keep],initial=-np.inf)
    w=np.concatenate([x[which]for x,which in zip(X,survivors)])
    val,ix,extra=launch(w,G)
    first=0
    for k,u in enumerate(survivors):
        if len(u):
            top=int(np.argmax(val[first:first+len(u)]))
            if val[first+top]>best[k]:
                best[k]=val[first+top];pick[k]=u[top];ii[k]=ix[first+top]
            first+=len(u)
    assert np.all(ceil<best)and first==len(val)and np.isfinite(best).all()
    # At every selected site, and on complete CPU fields for a spread of records.
    v=X[np.arange(n),pick]
    m=F[ii]
    normal=v[:,0]+np.sum(m[:,:2]*v[:,1:3],axis=1)
    sx=np.sum(m[:,2::2]*v[:,3:],axis=1)
    sy=np.sum(m[:,3::2]*v[:,3:],axis=1)
    check_v=np.sqrt(normal**2+3*(sx**2+sy**2))
    delta=abs(check_v-best).max()
    complete=0
    if verify:
        for k in np.unique(np.linspace(0,n-1,7).astype(int)):
            delta=max(delta,abs(direct26(v[k],F).max()-best[k]))
            complete+=1
    assert delta<1.e-7
    direct=len(forGPU)+len(w)
    return dict(peak=best,step=pick+1,site=ii,normal=normal,sx=sx,sy=sy,pruned_hi=ceil),dict(
        histories=n,steps=steps,grid=len(F),direct=direct,pruned=n*steps-direct,visits=direct*len(F),
        cpu_fields=complete,err=delta,gpu_ms=ms+extra,wall_s=time.perf_counter()-t0)
def read26(meta,source):
    p=source/'runs'/meta['trial']/'loads.npz'
    assert sha(p)==meta['load_sha']
    with np.load(p)as f:
        return filt(f['wrench'],meta['us'])
def cases26(study=24):
    folder=LIVE if study==24 else LIVE25
    jobs=jread(folder/'lock.json')['jobs']
    runs=[jread(folder/'runs'/r['trial']/'meta.json')for r in jobs]
    assert all(r['converged']for r in runs)
    return folder,runs
def batch26(folder,runs,b,arm,limit=0):
    v=[q for q in runs if q['body']==b and q['arm']==arm and q['two_seconds']]
    if limit:v=v[:limit]
    with ThreadPoolExecutor(max_workers=5)as pool:
        loads=list(pool.map(lambda r:read26(r,folder),v))
    return v,loads
def take26(v,loads,j):
    arrays=[];ids=[]
    for q,x in zip(v,loads):
        for i,shaft in enumerate(NAMES):
            if shaft not in (j,j-3):continue
            w=x[:,i,:].copy()
            sign=np.array([1.,-1.,1.,-1.,1.,-1.])if shaft<3 else np.ones(6)
            w*=sign;w[:,0]/=AREAS[j]
            arrays.append(w);ids.append((q,shaft))
    return ids,np.stack(arrays)
def trial26(X,ids,b,j,nu,rule,n,nr,study):
    spec=Six(b,j,nu,n)
    z,f=spec.matrices(nr,rule)
    us=ids[0][0]['us'];v,cost=temporal(X,f,int(10000//us),True)
    tags=dict(study=study,arm=ids[0][0]['arm'],body=b,region=REGIONS[j],nu=nu,share=rule,n=n,layers=nr)
    out=[]
    for i,(r,shaft)in enumerate(ids):
        k=int(v['site'][i]);layer=(k//n)%nr
        row={q:a[i]for q,a in v.items()}
        load=X[i,int(v['step'][i])-1].copy()
        load[0]*=AREAS[j]
        if shaft<3:load[[1,3,5]]*=-1.
        out.append(dict(**tags,case=r['case'],group=r['group'],law=r['law'],shaft=shaft,us=us,**row,
                       component=k//(nr*n),layer=layer,angle=k%n,interior=int(0<layer<nr-1),
                       x=z[k].real,y=z[k].imag*(-1 if shaft<3 else 1),
                       F=load[0],Mx=load[1],My=load[2],T=load[3],Vx=load[4],Vy=load[5],load_sha=r['load_sha']))
    return out,{**tags,**cost}
def test():
    folder,runs=cases26(24)
    for b in ('S15','C'):
        v,w=batch26(folder,runs,b,'N',limit=4)
        for j in REGIONS:
            ids,X=take26(v,w,j)
            for n,layers in [(2048,9),(4096,17)]:
                out,cost=trial26(X,ids,b,j,.30,'area',n,layers,24)
                print(b,j,n,[round(x['peak'],3)for x in out],cost['direct'],round(cost['gpu_ms'],1),sum(x['interior']for x in out))
def run26(study,scope):
    if scope=='core':grids=[(2048,9),(4096,17)]
    elif scope=='fine':grids=[(8192,33)]
    else:grids=[(2048,9)]
    folder,runs=cases26(study)
    t=time.perf_counter();cost=[];out=[]
    bodies=sorted({r['body']for r in runs})
    arms=['N','K']if study==24 else ['K','U']
    label=f'26_{study}_{scope}'
    gpu=cp.cuda.runtime.getDeviceProperties(0)['name'];print('Using',gpu,flush=True)
    launch(np.ones((5,6)),cp.ones((8,3)))
    with Meter(label,.42)as meter:
        for b,arm in itertools.product(bodies,arms):
            if scope in ('sensitivity','fine')and arm!=arms[0]:continue
            meter.stage='shear_'+b+'_'+arm
            v,w=batch26(folder,runs,b,arm)
            for j in REGIONS:
                ids,X=take26(v,w,j)
                combos=[(.30,'area')]
                if scope=='sensitivity':
                    combos=[(.15,'area'),(.45,'area')]
                    if j==3:combos+=[(.30,s)for s in ('equal','large','inertia')]
                for n,layers in grids:
                    for nu,rule in combos:
                        sub,r=trial26(X,ids,b,j,nu,rule,n,layers,study)
                        out.extend(sub);cost.append(r)
                        print(b,arm,j,nu,rule,n,layers,'direct',r['direct'],'of',r['histories']*r['steps'],
                            'gpu %.1f ms elapsed %.1fs'%(r['gpu_ms'],time.perf_counter()-t),flush=True)
            csvout(label+'_peaks.csv',out);csvout(label+'_cost.csv',cost)
    print('finished',len(out),'histories',sum(a['visits']for a in cost),'visits',time.perf_counter()-t,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--test',action='store_true');p.add_argument('--study',type=int,default=24)
    p.add_argument('--scope',choices=['core','fine','sensitivity'],default='core')
    a=p.parse_args();test()if a.test else run26(a.study,a.scope)
