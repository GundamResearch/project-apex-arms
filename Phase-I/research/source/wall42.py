"""Equal-material full-wall averaging at every cumulative-area placement.
The angular profile is constant inside each column. This is a discretization.
"""
from location41 import *
FRACTIONS=(1,2,4,8,16,24,32,48,64,80,96,112,128)
def columns(body,g):
    q=read29(body,5,g)
    A=center29(q)[0]
    r,w=leggauss(6);nt={'d':128,'e':160,'f':192}[g]
    x,S,d=sample29(q[0],A,(r,r))
    W=(d*np.outer(w,w).ravel()).ravel()
    H=Mises()@S
    F=(H.swapaxes(1,2)@H)*W[:,None,None]
    F=F.reshape(-1,nt,36,6,6).sum(axis=(0,2))
    weights=W.reshape(-1,nt,36).sum(axis=(0,2))
    return F/weights[:,None,None],weights
def intervals(F,w,f):
    edge=np.r_[0,np.cumsum(w)/w.sum()];edge[-1]=1.
    x=np.r_[edge[:-1],edge[:-1]+1,2.]
    a=np.r_[edge[:-1],(edge[:-1]-f)%1.]if f<1. else np.array([0.])
    length=np.maximum(0,np.minimum((a+f)[:,None],x[None,1:])-np.maximum(a[:,None],x[None,:-1]))
    W=(length[:,:len(w)]+length[:,len(w):])/f
    assert abs(W.sum(axis=1)-1).max()<1e-12
    out=(W@F.reshape(len(F),36)).reshape(-1,6,6)
    assert np.linalg.eigvalsh(out).min()>0
    return out,a,W
def temporal42(X,F,stride,verify=False):
    """Sample endpoints then reject an interior time only if its upper
    bound is below the best retained endpoint. Never discard by interpolation
    of the stress alone. Return the winning time and site for every history.
    """
    t0=time.perf_counter()
    n,steps,_=X.shape
    i1,i2=np.triu_indices(6)
    L=np.sqrt(np.diagonal(F,axis1=1,axis2=2).max(axis=0))*(1+1.e-11)
    G=cp.asarray(np.ascontiguousarray(F[:,i1,i2].T*np.where(i1==i2,1.,2.)[:,None]))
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
    check_v=np.sqrt(np.einsum("ki,kij,kj->k",v,F[ii],v))
    delta=abs(check_v-best).max()
    complete=0
    if verify:
        for k in np.unique(np.linspace(0,n-1,5).astype(int)):
            delta=max(delta,abs(np.sqrt(((F@v[k])@v[k]).max())-best[k]))
            complete+=1
    assert delta<1.e-7
    direct=len(forGPU)+len(w)
    return dict(peak=best,step=pick+1,site=ii,pruned_hi=ceil),dict(
        histories=n,steps=steps,grid=len(F),direct=direct,pruned=n*steps-direct,visits=direct*len(F),
        cpu_fields=complete,err=delta,gpu_ms=ms+extra,wall_s=time.perf_counter()-t0)

def go():
    f,runs=data29(33)
    q,w=batch26(f,runs,'S15','K')
    ids,U=load29(q,w,5);stats=[];allrows=[];raw=[];cum=[]
    assert U.shape==(256,40000,6)
    t0=time.perf_counter()
    with Meter('42_windows',.8)as meter:
        for g in 'def':
            for b in ('F27','X31'):
                F,A=columns(b,g)
                for k,Q in enumerate(F):
                    cum.append(dict(mesh=g,body=b,col=k,mm2=A[k],**{f'm{i}{j}':Q[i,j]for i in range(6)for j in range(i,6)}))
                for frac in FRACTIONS:
                    meter.stage=f'{g}_{b}_{frac}'
                    curve,a,weight=intervals(F,A,frac/128.)
                    for alpha in (0,1):
                        Y=U.copy()
                        if not alpha:Y[:,:,4:]=0.
                        if frac==128:out,c=average(Y,curve[0]);out['site'][:]=0
                        else:out,c=temporal42(Y,curve,200,True)
                        info=dict(mesh=g,body=b,fraction128=frac,alpha=alpha)
                        load=Y[np.arange(len(ids)),out['step']-1]
                        direct=np.sqrt((np.einsum('ni,kij,nj->nk',load,F,load)*weight[out['site']]).sum(axis=1))
                        delta=abs(direct-out['peak']).max()
                        assert delta<1.e-7
                        stats.append(dict(**info,column_error=delta,**c))
                        packed=defaultdict(list)
                        for i,(r,j)in enumerate(ids):
                            line=dict(**info,case=r['case'],law=r['law'],shaft=j,step=out['step'][i],peak=out['peak'][i],start=a[out['site'][i]],
                                      pruned_hi=out['pruned_hi'][i],**dict(zip(KEYS,load[i])))
                            packed[r['case']].append(line)
                            raw.append(line)
                        for c,group in sorted(packed.items()):
                            assert len(group)==4
                            allrows.append(max(group,key=lambda r:r['peak']))
                        del Y
                    print(g,b,frac,len(raw),round(time.perf_counter()-t0,1),flush=True)
                csvout('42_full.csv',raw);csvout('42_peaks.csv',allrows);csvout('42_cost.csv',stats);csvout('42_columns.csv',cum)
if __name__=='__main__':go()
