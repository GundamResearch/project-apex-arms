"""High-resolution held-out context test. See protocol/07_resolution.md.
'pilot' uses only the first two scrambles from Test A. It never opens Test C.
"""
from io_apex import *
from population import *
from ensembles import FGRID,KEYS,pack_summary,cpu_cell
from design import envelope,record
from alternatives import shape_target
import numpy as np,pandas as pd,time,sys
from scipy.ndimage import gaussian_filter1d
from scipy.special import logit,expit
from concurrent.futures import ThreadPoolExecutor
R=OUT/'context'
SEEDS_C=[3053011+9941*b for b in range(8)]
GRID=np.round(np.arange(.1,.950001,.0025),6)
PROFILES=[(L,a) for L in (35,70,140) for a in (.35,1.)]
TIMES=(0,40,80,160,320,600)
SMALL=(0,1,2,3,5,10,11,12,13)
SPECTRA={'ends':Food(),'log':Food(11,1.)}
def measure(array,box=COARSE):
    # Only these projected outputs are required, including abundance and tail checks.
    x,h,z,d=box.mesh()
    y=array[:,:np.prod(box.shape())].reshape(-1,*box.shape())
    mass=y.sum((2,3))
    nx=mass.sum(1);a=mass/nx[:,None]
    mean=a@x;sd=np.sqrt(np.sum(a*(x-mean[:,None])**2,axis=1))
    kg=a@(M0*np.exp(x))
    b=y.sum((1,3))/nx[:,None];c=y.sum((1,2))/nx[:,None]
    edge=np.maximum.reduce([a[:,0]+a[:,-1],b[:,0]+b[:,-1],c[:,0]+c[:,-1]])
    if nx.min()<=0:raise ArithmeticError('density lost')
    return np.stack([mean,sd,kg,a[:,x<np.log(.5)].sum(1),nx,b@h,c@z,edge],axis=-1)
METRICS=['x','sd','kg','small','density','h','z','edge']
def targets(f,food):
    if food.bins==2:return np.stack([1-f,f],-1)
    return np.array([shape_target(food.bins,float(p),'log') for p in f])
def trial(w,food,grid=GRID,profiles=PROFILES,times=TIMES):
    from gpu import Batch,pack
    ms=[Population(v,COARSE,food) for v in w]
    driver=Batch(ms,True)
    n=len(w);m=len(grid);g=food.bins
    labels=np.repeat(np.arange(n,dtype=np.int32),m)
    stocks=np.array([v.stock for v in w])
    def schedule(a):
        share=targets(expit(logit(grid)+a),food)
        return (stocks[:,None,None]*share[None,:,:]).reshape(n*m,g)
    fixed=schedule(0.)
    initial=pack([v.initial() for v in ms])[labels]
    def run(p0,z,counts,snapshot,pre=False):
        z=np.repeat(np.stack(z,1),counts,axis=1)
        driver.init(p0,z,labels)
        previous=0
        vals=[]
        first=None
        for j in snapshot:
            driver.execute(24,previous,j)
            state=driver.output()
            if pre and j==100:first=state
            vals.append(measure(state).reshape(n,m,-1))
            previous=j
        return np.stack(vals,1),first
    base,checkpoint=run(initial,[fixed],[1600],[100,1200,1600],True)
    contrast=[];later=[];edge=[]
    for L,a in profiles:
        hi=schedule(a);lo=schedule(-a)
        snaps=[t+2*L for t in times]
        early,_=run(checkpoint,[hi,lo,fixed],[L,L,max(times)],snaps)
        late,_=run(checkpoint,[lo,hi,fixed],[L,L,max(times)],snaps)
        contrast.append(late[...,0]-early[...,0])
        later.append((late-early)[:,times.index(160),:,:-1])
        edge.append(np.maximum(early[...,-1].max(1),late[...,-1].max(1)))
    out=dict(stationary=base[:,2],drift=abs(base[:,1,:,0]-base[:,2,:,0]),contrast=np.stack(contrast,1),lag160=np.stack(later,1),edge=np.stack(edge,1))
    for k,z in out.items():
        if not np.all(np.isfinite(z)):raise ArithmeticError(k)
    return out
def sample(j):return envelope(5,SEEDS_C[j])
def stem(spectrum,j,i):return R/f'{spectrum}_{j:02d}_{i:02d}.npz'
def simulate():
    R.mkdir(exist_ok=True,parents=True)
    per=1600+sum(2*(2*L+max(TIMES)) for L,a in PROFILES)
    options=dict(grid=GRID.tolist(),profiles=PROFILES,times=TIMES,columns=METRICS,spectra=list(SPECTRA),seeds=SEEDS_C,per=per,batch=4)
    put(R/'protocol.json',options)
    t=time.perf_counter()
    for j in range(len(SEEDS_C)):
        w=sample(j)
        dump(R/f'worlds_{j}.csv',record(w,j))
        for style,food in SPECTRA.items():
            for i in range(0,32,4):
                dst=stem(style,j,i);meta=dst.with_suffix('.json')
                if meta.exists() and dst.exists() and get(meta)['sha256']==sha(dst):continue
                now=time.perf_counter()
                v=trial(w[i:i+4],food)
                with dst.with_suffix('.tmp').open('wb') as h:np.savez_compressed(h,**v)
                dst.with_suffix('.tmp').replace(dst)
                n=4*len(GRID)
                info=dict(settings=n,pairs=n*len(PROFILES),cycles=n*per,food=style,block=j,start=i,elapsed=time.perf_counter()-now,finished=utc(),sha256=sha(dst))
                put(meta,info)
                print(j,style,i,round(info['elapsed'],2),round(time.perf_counter()-t,2),flush=True)
def saved(style,j):
    blocks=[]
    for i in range(0,32,4):
        dst=stem(style,j,i)
        assert sha(dst)==get(dst.with_suffix('.json'))['sha256']
        with np.load(dst) as f:blocks.append(dict(f))
    return {k:np.concatenate([a[k] for a in blocks]) for k in blocks[0]}
def selection(still,immediate,f=GRID):
    grad=abs(np.gradient(still[...,0],logit(f),axis=1,edge_order=1))
    smooth=gaussian_filter1d(grad,sigma=12,mode='reflect',truncate=4,axis=1)
    np.testing.assert_allclose(f[::10],FGRID)
    coarse=abs(np.gradient(still[:,::10,0],logit(f[::10]),axis=1,edge_order=1))
    return dict(smooth=smooth.argmax(1),raw=grad.argmax(1),spread=still[...,1].argmax(1),
       fixed=np.full(len(still),np.argmin(abs(f-.75))),coarse=coarse.argmax(1)*10,immediate=immediate.argmax(1))
def scores(still,immediate,values):
    rules=selection(still,immediate)
    dmax=values.max(1)
    best=values.argmax(1)
    r=np.arange(len(still))
    out=dict(peak=dmax,median=np.median(values,axis=1),average=values.mean(1),position=GRID[best],larger02=np.mean(values>.02,axis=1),larger10=np.mean(values>.10,axis=1),width50=(values>=(.5*dmax)[:,None]).sum(1)*.0025)
    rel=np.divide(values,dmax[:,None],where=dmax[:,None]>1e-10,out=np.zeros_like(values))
    out['yield_uniform']=rel.mean(1)
    for k,p in rules.items():
        out['pick_'+k]=GRID[p]
        out['yield_'+k]=rel[r,p]
        out['error_'+k]=GRID[p]-GRID[best]
    return out
def decisions(d,p):
    a=d[(d.spectrum=='ends')&(d.lag==160)]
    x=a[(a.duration==70)&(a.amp==1.)]
    y=p[(p.duration==70)&(p.amp==1.)&(p.lag==160)]
    b=a[~((a.duration==70)&(a.amp==1.))]
    others=b.groupby(['duration','amp']).yield_smooth.mean()
    assert len(others)==5
    sm=x.yield_smooth.mean()
    gain=sm-x.yield_raw.mean()
    prop=y.both.mean()
    n=(others>=.75).sum()
    return dict(C1=bool(sm>=.82 and gain>=.12),C2=bool(prop>=.85),C3=bool(n>=4),smoothed=float(sm),raw=float(x.yield_raw.mean()),gain=float(gain),both=float(prop),transfer=int(n))
def process():
    allsc=[];comp=[]
    for j in range(len(SEEDS_C)):
        s={k:saved(k,j) for k in SPECTRA}
        for r,(L,amp) in enumerate(PROFILES):
            for t,h in enumerate(TIMES):
                rows={}
                for k,z in s.items():
                    d=abs(z['contrast'][:,r,t,:])
                    a=abs(z['contrast'][:,r,0,:])
                    rec=scores(z['stationary'],a,d)
                    rec['edge_at_best']=z['edge'][:,r,:][np.arange(32),d.argmax(1)]
                    frame=pd.DataFrame(dict(block=j,world=range(32),duration=L,amp=amp,lag=h,spectrum=k,**rec))
                    allsc.append(frame)
                    rows[k]=d
                a,b=rows.values()
                q=dict(lower_peak=b.max(1)<a.max(1),higher_median=np.median(b,axis=1)>np.median(a,axis=1),lower_mean=b.mean(1)<a.mean(1),ratio=a.max(1)/b.max(1),
                    share=(b>a).mean(1),share02=(b>a+.02).mean(1),share_ends02=(a>b+.02).mean(1),net_effect=(a-b).mean(1))
                q['both']=q['lower_peak']&q['higher_median']
                frame=pd.DataFrame(dict(block=j,world=range(32),duration=L,amp=amp,lag=h,**q))
                comp.append(frame)
    d=pd.concat(allsc,ignore_index=True);p=pd.concat(comp,ignore_index=True)
    d.to_csv(R/'yield.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    p.to_csv(R/'paired.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    stats=decisions(d,p)
    perblock=[dict(block=int(k),**decisions(v,p[p.block==k])) for k,v in d.groupby('block')]
    put(R/'decisions.json',dict(all=stats,blocks=perblock))
    yields=d.groupby(['spectrum','duration','amp','lag'])[[k for k in d if k.startswith('yield_')]].mean().reset_index()
    yields.to_csv(R/'yields.csv',index=False)
    p.groupby(['duration','amp','lag']).mean(numeric_only=True).drop(columns=['block','world']).to_csv(R/'comparisons.csv')
    print(stats)
    print(yields[(yields.spectrum=='ends')&(yields.lag==160)].round(4).to_string(index=False))
def pilot():
    from dense import load_dense,FINE
    take=np.searchsorted(FINE,GRID)
    z=[load_dense('ends',i) for i in range(2)]
    still=np.concatenate([a['stationary'][:,take] for a in z])
    x=np.concatenate([a['change'][...,0][:,:,take] for a in z])
    q=scores(still,abs(x[:,0]),abs(x[:,2]))
    print({k:float(v.mean()) for k,v in q.items() if k.startswith('yield_')})
    from prospective import worlds
    for style,food in SPECTRA.items():
        z=trial(worlds(0)[:1],food,grid=GRID[::50],profiles=[(70,1.)])
        saved_batch=load_dense(style,0)
        ref=saved_batch['change'][0,:,:,0][:,take[::50]]
        out=z['contrast'][0,0,[0,1,3,4,5],:]
        print(style,float(abs(ref-out).max()))
        np.testing.assert_allclose(ref,out,atol=5e-11)
def cpu_checks():
    rows=[]
    from native import has_simd
    for j in range(len(SEEDS_C)):
        for style,food in SPECTRA.items():
            v=saved(style,j)
            design=sample(j)
            for r,(L,a) in enumerate(PROFILES):
                i=(7*r+5*j)%32
                k=(178*j+125*r)%len(GRID)
                backend='avx' if has_simd() else 'scalar'
                c=cpu_cell(design[i],float(GRID[k]),food=food,L=L,amp=a,lags=TIMES,implementation=backend)
                _,late,early=np.split(c,[5,5+len(TIMES)],0)
                err=max(abs((late[:,1]-early[:,1])-v['contrast'][i,r,:,k]))
                err0=abs(c[4,1]-v['stationary'][i,k,0])
                assert max(err,err0)<1e-7
                rows.append(dict(block=j,spectrum=style,world=i,f=GRID[k],L=L,a=a,error=err,err0=err0,backend=backend,cycles=1600+2*(2*L+max(TIMES))))
    dump(R/'crosscheck.csv',rows)
if __name__=='__main__':
    for item in sys.argv[1:]:
        {'pilot':pilot,'simulate':simulate,'scores':process,'verify':cpu_checks}[item]()
