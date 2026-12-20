"""BL3. Paired counterfactual distributions with and without genuine roots.
Publication Eq. 1 is independently checked by direct summation on a subsample.
"""
from life_bounds import *
from scipy.stats import norm
from time import perf_counter
from itertools import product
from functools import lru_cache
N=1_000_000
SEED=995833324
D3=L/'sensitivity'
LAWS={'width':(.001,1.,1),'conditioned':(.001,1.,0),'terminal4':(.0001,1.,0),'quarter':(.001,.25,0),'terminal0':(0.,1.,0)}
AEN=['Reptile','Bird','Both'];MODE=list(FEC)+['mix']
SPEC=[(a,j) for a in (0,1) for j in range(5)]+[(2,4)]
HEAD='feasible lower shape R raw_age normalized_age kg density cumulative_per_area N_for_assumed_area'.split()
def samples(n=N,seed=SEED,style='round',area=2.3e6):
    rng=np.random.default_rng(seed)
    x=np.empty((n,9),float)
    x[:,:4]=[7090.,15.5,2.991,area]+rng.standard_normal((n,4))*np.array([1985.,1.5,1.188,880000.])/norm.ppf(.975)
    x[:,1]={'round':np.rint,'floor':np.floor,'ceil':np.ceil}[style](x[:,1])
    x[:,4]=rng.uniform(1.2e6,3.6e6,n)
    x[:,5]=rng.integers(2,size=n)
    x[:,6]=rng.integers(4,size=n)
    good=(x[:,0]>0.)&(x[:,1]>=1)&(x[:,1]<24)&(x[:,3]>0.)
    x=x[good].copy()
    x[:,7]=annual(x[:,0],'Reptile')
    x[:,8]=annual(x[:,0],'Bird')
    assert (x[:,7:]>0.).all() and np.isfinite(x).all()
    return x
@lru_cache(maxsize=1)
def compiled():
    from device_log import cp
    return cp.RawKernel((ROOT/'src/life_kernel.cu').read_text(), 'draw',options=('--fmad=false','--std=c++17'))
def evaluate(x,n,a,k,w):
    from device_log import cp
    f,scale,old=LAWS[w]
    out=cp.empty((len(x),10),'f8')
    compiled()(((len(x)+127)//128,),(128,),(x,out,np.int32(n),np.int32(a),np.int32(k),np.float64(f),
                 np.float64(scale),np.int32(old),np.int32(len(x))))
    return out.get()
def assess(x,y,age,a,k,w,checks=16):
    f,q,old=LAWS[w];valid=y[:,0]>0;mask=valid|bool(old)
    delta=np.zeros(10)
    for u,t in zip(x[:checks],y[:checks]):
        s=int(u[1]);form=MODE[int(u[6]) if k==4 else k]
        b=schedule(age,s,u[7+(int(u[5]) if a==2 else a)],form)*q
        l,h=infer_limits(b,f)
        assert (l<1<h)==bool(t[0])
        sample=np.zeros(10);sample[:2]=[l<1<h,l]
        if l<1<h or old:
            lam=legacy(b) if old else solve(b,f)
            p=surv(lam,age,f)
            v=indicators(p,b,s)
            kg=p[s:]@growth(age,u[0])[s:]/p[s:].sum()
            rho=(10.**u[2])*(kg*1000.)**(-.75)
            val=rho*u[4]/(v['moment'] if old else v['normalized'])
            sample[2:]=lam,v['R'],v['moment'],v['normalized'],kg,rho,val,val*u[3]
        delta=np.maximum(delta,abs(sample-t)/np.maximum(1.,abs(sample)))
    assert np.isfinite(y).all() and delta.max()<1.e-8,delta
    assert np.all((y[mask,5]<=age+1.e-8)&(y[mask,5]>=x[mask,1]-1.e-8))
    if not old and valid.any():assert abs(y[valid,3]-1).max()<2.e-10
    return delta
def design():
    for age in (28,33,40):
        for a,j in SPEC:
            for w in LAWS:
                if age!=28 and (w=='width' or j!=4):continue
                yield age,a,j,w,'round'
    for style in ['floor','ceil']:
        for a,j in [(0,0),(0,4),(1,0),(1,4),(2,4)]:
            for w in ['conditioned','terminal4','quarter','width']:
                yield 28,a,j,w,style
def measures(y,age,a,j,w,x):
    good=y[:,0]>0
    choose=good|(w=='width')
    u=y[choose];g=x[choose,1]
    out=dict(last=age,model=AEN[a],form=MODE[j],law=w,n=len(x),feasible=int(good.sum()),fraction=good.mean(),reported=len(u),
       bad_age=int(np.sum((u[:,4]>age)|(u[:,4]<g))),
       bad_normalized=int(np.sum((u[:,5]>age+1.e-8)|(u[:,5]<g-1.e-8))),
       residual=float(abs(u[:,3]-1.).max()) if len(u) else -1.)
    if len(u):
        for k,v in enumerate(HEAD):
            data=u[:,k]
            t=np.quantile(data,[.025,.5,.975])
            out.update({v+'_q025':t[0],v+'_median':t[1],v+'_q975':t[2]})
    return out
def run():
    from device_log import cp, Meter, model
    D3.mkdir(exist_ok=True,parents=True)
    rows=[];info=[];checks=[];cached=''
    with Meter(.32) as meter:
        for i,(age,a,j,w,t) in enumerate(design()):
            f=D3/f'item{i:03d}.json';s=f.with_suffix('.npz')
            if t!=cached:
                x=samples() if t=='round' else samples(131072,SEED+20202,t)
                gx=cp.asarray(x);cached=t
                info.append(dict(seed=SEED if t=='round' else SEED+20202,rounding=t,total=N if t=='round' else 131072,valid=len(x),
                     AEN=np.bincount(x[:,5].astype(int)).tolist(),functions=np.bincount(x[:,6].astype(int)).tolist(),preview=x[:3].tolist()))
            if f.exists() and s.exists():
                rec=get(f)
                assert rec['sha']==sha(s)
            else:
                meter.active='kernel'
                t0=perf_counter();y=evaluate(gx,age,a,j,w);wall=perf_counter()-t0
                meter.active='checks'
                delta=assess(x,y,age,a,j,w)
                outcome=measures(y,age,a,j,w,x)
                with s.with_suffix('.tmp').open('wb') as fp:
                    np.savez_compressed(fp,x=x[:256],y=y[:256],feasible=np.packbits(y[:,0]>0))
                s.with_suffix('.tmp').replace(s)
                rec=dict(sha=sha(s),check=delta.tolist(),kernel_time=wall,row=outcome|dict(rounding=t),seconds=perf_counter()-t0)
                put(f,rec)
            rows.append(dict(**rec['row'],kernel_time=rec['kernel_time'],elapsed=rec['seconds']))
            checks.append(rec['check'])
            if i%6==0:print(i,t,age,a,j,w,rows[-1]['fraction'],round(rows[-1]['elapsed'],3),flush=True)
    pd.DataFrame(rows).to_csv(D3/'summaries.csv',index=False)
    put(D3/'run.json',dict(draws=info,tests=len(rows)*16,limiting_error=np.max(checks,0).tolist(),total=sum(q['n'] for q in rows),
                     stats=meter.stats(),gpu=model()))
    if meter.records:dump(D3/'samples.csv',meter.records)
if __name__=='__main__':run()
