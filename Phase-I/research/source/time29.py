"""Six physical stresses from 3-D FE transfer maps. Maximize the norm over
all discrete integration times using a Lipschitz remainder on each load chord.
GPU evaluates packed quadratic forms. CPU checks the Cauchy components directly.
"""
from make29 import *
from functools import lru_cache
import cupy as cp
from time26 import cases26,batch26,NAMES
from report21 import CELLS
from collections import defaultdict
@lru_cache(None)
def kernel29():
    p=Path(__file__).with_name('stress29.cu')
    return cp.RawKernel(p.read_text('utf-8'),'field29')
def launch(a,p):
    n,m=len(a),p.shape[1]
    assert p.shape==(21,m) and a.shape==(n,6) and a.dtype==np.float64 and p.dtype==np.float64
    if n==0:return np.empty(0),np.empty(0,dtype=int),0.
    w=cp.asarray(np.ascontiguousarray(a))
    y=cp.empty(n,'f8');i=cp.empty(n,'i4')
    st=cp.cuda.Event();ed=cp.cuda.Event();st.record()
    kernel29()((n,),(256,),(w,p,y,i,np.int32(n),np.int32(m)))
    ed.record();ed.synchronize()
    return y.get(),i.get(),cp.cuda.get_elapsed_time(st,ed)

def vm_from_stress(x):
    a,b,c,d,e,f=x.T
    return np.sqrt(.5*((a-b)**2+(a-c)**2+(b-c)**2)+3.*(d*d+e*e+f*f))
def coefs(F):
    M=Mises()@F
    H=M.swapaxes(1,2)@M
    i,j=np.triu_indices(6)
    L=np.sqrt(np.diagonal(H,axis1=1,axis2=2).max(axis=0))*(1+1.e-12)
    return cp.asarray(np.ascontiguousarray(H[:,i,j].T*np.where(i==j,1.,2.)[:,None])),L
def temporal(X,F,stride,verify=False):
    """Sample endpoints then reject an interior time only if its upper
    bound is below the best retained endpoint. Never discard by interpolation
    of the stress alone. Return the winning time and site for every history.
    """
    t0=time.perf_counter()
    n,steps,_=X.shape
    G,L=coefs(F)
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
    stress=(F[ii]@v[:,:,None]).squeeze(-1)
    check_v=vm_from_stress(stress)
    delta=abs(check_v-best).max()
    complete=0
    if verify:
        for k in np.unique(np.linspace(0,n-1,5).astype(int)):
            delta=max(delta,abs(vm_from_stress(F@v[k]).max()-best[k]))
            complete+=1
    assert delta<1.e-7
    direct=len(forGPU)+len(w)
    return dict(peak=best,step=pick+1,site=ii,pruned_hi=ceil,
             **dict(zip(['xx','yy','zz','xy','yz','xz'],stress.T))),dict(
        histories=n,steps=steps,grid=len(F),direct=direct,pruned=n*steps-direct,visits=direct*len(F),
        cpu_fields=complete,err=delta,gpu_ms=ms+extra,wall_s=time.perf_counter()-t0)

def load29(v,w,j):
    ids=[];loads=[]
    for q,x in zip(v,w):
        for i,k in enumerate(NAMES):
            if k not in (j,j-3):continue
            y=x[:,i,:].copy()
            if k<3:y[:,[1,3,5]]*=-1.
            ids.append((q,k));loads.append(y)
    return ids,np.stack(loads)
def fmt29(b,j,tag,shift=0,probes=5,side=0):
    q=read29(b,j,tag,shift)
    t=np.linspace(-1,1,probes)
    return result(q,(t,t),side)
def data29(study):
    f=OUT/('live'+str(study))
    runs=[jread(f/'runs'/r['trial']/'meta.json')for r in jread(f/'lock.json')['jobs']if r['arm']=='K']
    assert all(r['converged']for r in runs)
    return f,runs
def analyze(study,tag,opt='main'):
    folder,runs=data29(study)
    choices=sorted({q['body']for q in runs})
    label=f'29_{study}_{tag}_{opt}'
    if opt=='main':plans=[(0,5,0)]
    if opt=='length':plans=[(-1,5,0),(1,5,0),(2,5,0)]
    if opt=='sample':plans=[(0,9,0),(0,5,-1),(0,5,1)]
    rows=[];costs=[];t=time.perf_counter()
    with Meter(label,.6)as meter:
        for src in ['S15']+sorted(set(choices)-{'S15'}):
            v,w=batch26(folder,runs,src,'K')
            for j in (5,3):
                ids,X=load29(v,w,j)
                test=choices if src=='S15'and opt=='main'else [src]
                for b,(shift,points,side)in itertools.product(test,plans):
                    meter.stage=src+'_'+b+'_'+REGIONS[j]
                    z,F=fmt29(b,j,tag,shift,points,side)
                    out,cost=temporal(X,F,200,True)
                    meta=dict(study=study,source=src,body=b,region=REGIONS[j],n=tag,span=round(1100*2**shift),side=side,points=points)
                    for i,(r,k)in enumerate(ids):
                        rec={q:h[i]for q,h in out.items()}
                        pos=z[rec['site']]
                        rows.append(dict(**meta,case=r['case'],block=r['block'],law=r['law'],shaft=k,x=pos.real,y_canonical=pos.imag,
                             **rec,**dict(zip(['F','Mx','My','T','Vx','Vy'],X[i,rec['step']-1])),load_sha=r['load_sha']))
                    costs.append(dict(**meta,**cost))
                    print(src,b,j,tag,shift,points,side,'direct',cost['direct'],'gpu %.2f ms, CPU discrepancy %.3g elapsed %.2f'%(
                       cost['gpu_ms'],cost['err'],time.perf_counter()-t),flush=True)
            csvout(label+'_peaks.csv',rows);csvout(label+'_cost.csv',costs)
    print(label,len(rows),'peaks',sum(r['visits']for r in costs),'visits',time.perf_counter()-t)
if __name__=='__main__':analyze(int(sys.argv[1]),sys.argv[2],sys.argv[3] if len(sys.argv)>3 else 'main')
