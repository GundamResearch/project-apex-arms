"""Search exact-pole contacts, cache only a ranked subset and audit the maximizers."""
from pinch import *
def excursion(ix=None):
    # Do not use ROM rounded up to the next atlas tier. Use the original knot angles.
    if ix is None:ix=np.arange(269001)
    i,j,k=np.unravel_index(ix,(81,81,41))
    return np.maximum(np.maximum(i,j),np.abs(4*k-80))/40.
def summaries(name,L,shape,z,motion,candidates=32):
    expect=pd.read_csv(LIFT/'loads.csv.gz')
    estimates=expect[(expect.kind==name)&(expect.L==L)&(expect.axis=='up')&(expect.allowance=='zero')&(expect.shoulder==1.)&(expect.body==shape)]
    lim={(r.mobility,r.mu):r.R_at_stan for r in estimates.itertuples()}
    # L=.75 is not in the BV1 table. The direct calculation below covers it as well.
    q=raw()
    low={float(i['rom']):val(i['lo']) for i in q if i['angle']==0 and i['name']==name}
    best=[];metrics=[];values=[]
    base=dict(name=name,L=L,shape=shape)
    for r in HINGES:
        m=motion<=r
        ix=np.flatnonzero(m)
        w=z[m]
        summary=base|dict(motion=r,positions=len(w),potential=len(w)*len(PHASE),
              passed=int(w[:,0].sum()),placed=int(w[:,1].sum()),no_collision=int(w[:,2].sum()),
              admissible=int(w[:,3].sum()),small_meal=int(w[:,4].sum()))
        for j,mu in enumerate(FRICTION):
            a,c=SIZES[shape]
            width=W+val(L)*low[r]
            if width>0:
                ceiling=upper(1300*certified(c,str(mu),'0')/(G*(4*A.pi()*950*val(a)*val(c)/3)*width**3))
                if (r,mu) in lim:assert abs(ceiling-lim[r,mu])<1.e-8*max(1.,ceiling)
            else:ceiling=np.inf
            for band in range(2):
                state=summary|dict(rate=j,mu=mu,discount=int(j==NC-1),band=band,ceiling=float(ceiling) if np.isfinite(ceiling) else None)
                k=5+(j+NC*band)*4
                count=int((w[:,k]>0).sum())
                margin=w[:,k]
                if count>0:
                    ii=int(margin.argmax());id0=int(ix[ii])
                    maximum=margin[ii]
                    assert maximum<=ceiling+2.e-7
                    x=audit(name,L,shape,id0,j,w[ii,k:k+4])
                    assert not band or 9<=x['kg_335']<=12
                    best.append(state|dict(pose=id0)|x)
                    if j==1:
                        part=np.argpartition(-margin,min(len(w)-1,candidates))[:candidates]
                        for a0 in part[np.argsort(-margin[part])]:
                            if margin[a0]<=0:continue
                            values.append([r,band,ix[a0],*w[a0,k:k+4]])
                metrics.append(state|dict(positive=count,top=margin.max(),lift=int((margin>=1.).sum()),
                      lift335=int((margin>=float(S0)).sum())))
    return best,metrics,np.array(values,'f8').reshape(-1,7)
def panel():
    PINCH.mkdir(parents=True,exist_ok=True)
    path=PINCH/'pool';path.mkdir(exist_ok=True)
    data0=dict(lengths=LARRAY,names=['basis','inner','shift'],shapes=SIZES,
         motion=HINGES.tolist(),angle=PHASE.tolist(),coeffs=FRICTION.tolist(),raw=['mobility','small','pose','share','phase','h','support'])
    put(PINCH/'design.json',data0);signature=sha(PINCH/'design.json')
    rows=[];scores=[];timepoints=[]
    t=perf_counter()
    with Meter(.3) as measure:
        for i,(name,L,shape) in enumerate(product(data0['names'],LARRAY,SIZES)):
            measure.active=f'p{i:03d}'
            f=path/(measure.active+'.json');u=f.with_suffix('.npz')
            if f.exists() and u.exists():
                z=get(f);assert z['sha']==sha(u) and z['sig']==signature
            else:
                t0=perf_counter()
                args=data(name,L,shape)
                m=excursion();q=run(args,True)
                t1=perf_counter()
                b,h,y=summaries(name,L,shape,q,m)
                np.savez_compressed(u,sample=y)
                elapsed=perf_counter()-t0
                j=dict(name=name,L=L,shape=shape,run=t1-t0,elapsed=elapsed,
                   trials=len(q)*len(PHASE),screened=int(q[:,1].sum()),accepted=int(q[:,3].sum()),
                   max_error=max((x['cone_error'] for x in b),default=0.),peak=max((x['residual'] for x in b),default=0.))
                z=dict(metrics=h,examples=b,timing=j,sha=sha(u),sig=signature)
                put(f,z)
            rows+=z['examples'];scores+=z['metrics'];timepoints.append(z['timing'])
            if i%4==3:
                print(i+1,name,L,len(rows),z['timing']['accepted'],round(perf_counter()-t,2),flush=True)
                if measure.records:dump(PINCH/('device_'+measure.stamp.replace(':','-')+'.csv'),measure.records)
    df=pd.DataFrame(scores);ex=pd.DataFrame(rows);p=pd.DataFrame(timepoints)
    df.to_csv(PINCH/'limits.csv',index=False);ex.to_csv(PINCH/'best.csv',index=False);p.to_csv(PINCH/'timing.csv',index=False)
    view=df.query("shape=='wide' and rate==1 and band==0")
    print(view.pivot(index=['name','L'],columns='motion',values='top').round(4).to_string())
    review=dict(number=len(p),cases=int(p.trials.sum()),placed=int(p.screened.sum()),clear=int(p.accepted.sum()),
          socp=len(ex),max_conic=p.max_error.max(),balance=p.peak.max(),runtime=p.elapsed.sum(),cuda_plus_input=p.run.sum(),
          stats=measure.stats(),model=model())
    put(PINCH/'review.json',review);print(review)
if __name__=='__main__':panel()
