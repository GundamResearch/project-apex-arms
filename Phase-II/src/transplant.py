"""Exact state crosses at the join, channel controls and within-size accounting.
Post hoc mechanistic explanation, with all matched rows retained.
"""
from prospective import *
from panel import marginal,stat_from
from native import has_simd,Native
from concurrent.futures import ThreadPoolExecutor
from math import comb
import time,os,sys
R=OUT/'transplant'
THRESH=np.log(.5)
NAMES4=('predator','density','resources','defences')
NAMES6=('size_groups','mass_within','form_given_mass','density','resources','defences')
class Factor:
    """Length-normalized conditional, among-size and between-size distributions."""
    def __init__(self,m,s):
        groups=(m.mass_grid>=THRESH).astype(int)
        p=s.P.reshape(len(groups),-1)
        mass=p.sum(1)
        n=s.P.sum()
        count=np.bincount(groups,weights=mass)
        self.n=n
        self.group=count[groups]/n
        self.within=np.divide(mass,count[groups],out=np.zeros_like(mass),where=count[groups]>0)
        self.shape=np.divide(p,mass[:,None],out=np.zeros_like(p),where=mass[:,None]>0)
        self.P=s.P;self.R=s.R
        self.K=s.R.sum(1)
        self.z=s.R/self.K[:,None]
        if min(count.min(),mass.min(),self.K.min())<=0.:raise ArithmeticError('unsupported cross')
def graft(a,b,i):
    pick=[b if i&(1<<k) else a for k in range(6)]
    prop,relative,form,number,stocks,defence=pick
    P=number.n*((prop.group*relative.within)[:,None]*form.shape).ravel()
    R=stocks.K[:,None]*defence.z
    return State(P,R)
MASKS=np.array([(7 if i&1 else 0)+8*(i>>1) for i in range(16)])
def weights(n):
    W=np.zeros((n,1<<n))
    for i in range(1<<n):
        j=i.bit_count()
        for d in range(n):
            if i&(1<<d):continue
            w=1./(n*comb(n-1,j))
            W[d,i]-=w;W[d,i|(1<<d)]+=w
    return W
W6=weights(6);W4=weights(4)
def decompose(arr):
    detail=np.tensordot(W6,arr,axes=(1,0))
    coarse=np.tensordot(W4,arr[MASKS],axes=(1,0))
    np.testing.assert_allclose(coarse.sum(0),arr[-1]-arr[0],rtol=1e-9,atol=1e-8)
    np.testing.assert_allclose(detail.sum(0),arr[-1]-arr[0],rtol=1e-9,atol=1e-8)
    return coarse,detail
def setup(m,f,L=70,pre=100,amp=1.,treatment='shape',mode='coupled',start=None):
    e=Native(m,has_simd())
    center=logit(f)-logit(m.w.heavy)
    if start is None:start=e.run(np.full(pre,center))
    z=schedules(m,[f],amp,treatment)[:,0,:]
    a,b=[e.run(np.repeat(z[items],L,axis=0),start,mode) for items in ([2,1],[1,2])]
    return e,start,a,b,z[0]
def trace_all(w,food,f,box,steps=LAGS):
    m=Population(w,box,food)
    e,s,a,b,k=setup(m,f)
    u,v=Factor(m,a),Factor(m,b)
    S=[graft(u,v,i) for i in range(64)]
    seq=np.repeat(k[None,:],max(steps),axis=0)
    arr=[]
    for i in range(16):
        comp=cross(a,b,i)
        np.testing.assert_allclose(comp.P,S[MASKS[i]].P,rtol=1.e-11,atol=1.e-30)
        np.testing.assert_allclose(comp.R,S[MASKS[i]].R,rtol=1.e-11,atol=1.e-30)
    for t in S:
        _,states=e.trace(seq,t,times=steps)
        y=np.stack([np.r_[r.P,r.R.ravel()] for r in states.values()])
        arr.append(pack_summary(m,y)[:,:len(KEYS)])
    return np.stack(arr),np.stack([np.r_[t.P,t.R.ravel()] for t in (s,a,b)])
def conditions(nblock=2):
    a=pd.read_csv(OUT/'landscape'/'by_spectrum.csv')
    for spec in ('ends','log'):
        yield dict(block=-1,world=0,f=.76,spectrum=spec,family='anchor',box=STANDARD,food=designs()[spec],w=BASELINE)
        for j in range(nblock):
            tab=a[(a.spectrum==spec)&(a.block==j)].set_index('world')
            for i,w in enumerate(worlds(j)):
                yield dict(block=j,world=i,f=float(tab.loc[i,'pick_gradient']),spectrum=spec,family='gradient',box=COARSE,food=designs()[spec],w=w)
def all_records(arr,name):
    ci,di=decompose(arr)
    cases=[]
    for j,h in enumerate(LAGS):
        for k,measure in enumerate(['x','h','z','kg','bite_N','turn','P','small','def']):
            l=KEYS.index(measure)
            gap=arr[63,j,l]-arr[0,j,l]
            cases.append(dict(**name,measure=measure,lag=h,early=arr[0,j,l],late=arr[63,j,l],gap=gap,
                predator_graft=arr[7,j,l]-arr[0,j,l],predator_needed=arr[63,j,l]-arr[56,j,l],
                prey_reset=arr[15,j,l]-arr[0,j,l],prey_only=arr[48,j,l]-arr[0,j,l],
                total_abs_coarse=abs(ci[:,j,l]).sum(),total_abs_detail=abs(di[:,j,l]).sum(),
                **{'s4_'+t:ci[i,j,l] for i,t in enumerate(NAMES4)},**{'s6_'+t:di[i,j,l] for i,t in enumerate(NAMES6)}))
    return cases
def make(k):
    R.mkdir(exist_ok=True,parents=True)
    i,design=k
    meta={key:v for key,v in design.items() if key not in ('w','food','box')}
    stem=R/f'cross_{i:03d}.npz'
    manifest=stem.with_suffix('.json')
    if stem.exists() and manifest.exists() and sha(stem)==get(manifest)['sha256']:
        with np.load(stem) as d:arr=d['trajectories']
    else:
        t=time.perf_counter()
        arr,raw=trace_all(**{k:design[k] for k in ('w','food','f','box')})
        np.savez_compressed(stem,join_states=raw,trajectories=arr)
        put(manifest,dict(**meta,elapsed=time.perf_counter()-t,sha256=sha(stem),updates=100+280+64*max(LAGS),box=asdict(design['box'])))
    return all_records(arr,meta)
def summary(df):
    x=df[(df.measure=='x')&(df.family=='gradient')]
    out=[]
    variables=[k for k in x if k.startswith('s4_') or k.startswith('s6_')]+['predator_graft','predator_needed','prey_reset','prey_only']
    for (sp,h),w in x.groupby(['spectrum','lag']):
        for k in variables:
            d=w.gap.to_numpy();p=w[k].to_numpy()
            out.append(dict(spectrum=sp,lag=h,channel=k,n=len(w),projection=(p@d)/(d@d),signed_mean=p.mean(),mae=np.mean(abs(p)),l1=np.mean(abs(p))/np.mean(abs(d)),error=np.linalg.norm(p-d)/np.linalg.norm(d),flip=int(np.sum(p*d<0))))
    return pd.DataFrame(out)
def full():
    R.mkdir(exist_ok=True,parents=True)
    put(R/'axes.json',dict(bits=list(NAMES6),four=NAMES4,base_mask='early-large',donor='late-large',common=LAGS,columns=KEYS,initial_order=['common','early-large','late-large']))
    plan=list(conditions())
    start=time.perf_counter()
    jobs=int(os.environ.get('APEX_JOBS',10))
    rows=[]
    with ThreadPoolExecutor(jobs) as pool:
        for i,z in enumerate(pool.map(make,enumerate(plan))):
            rows.extend(z)
            if i%8==0:print('cross',i,len(plan),round(time.perf_counter()-start,2),flush=True)
    a=pd.DataFrame(rows)
    a.to_csv(R/'effects.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    s=summary(a);s.to_csv(R/'summary.csv',index=False)
    print(s[(s.spectrum=='ends')&(s.lag==160)].round(5).to_string(index=False))
def control(item):
    d,regime,mode=item
    m=Population(d['w'],d['box'],d['food'])
    e,s,a,b,k=setup(m,d['f'],mode=mode,treatment=regime,amp=1.0 if regime=='shape' else .6)
    seq=np.repeat(k[None,:],max(LAGS),axis=0)
    x,y=[e.trace(seq,z,LAGS,mode)[1] for z in [a,b]]
    out=[]
    meta={key:v for key,v in d.items() if key not in ('w','box','food')}
    for timeh in LAGS:
        at,bt=x[timeh],y[timeh]
        r=stat_from(m,at,bt)
        tv=.5*abs(bt.P/bt.P.sum()-at.P/at.P.sum()).sum()
        if mode in ('product','neutral','frozen_predator') and tv>1e-9:raise ValueError((mode,tv))
        out.append(dict(**meta,mode=mode,treatment=regime,lag=timeh,TV=tv,**r))
    return out
def controls():
    R.mkdir(exist_ok=True,parents=True)
    plan=[(g,regime,mode) for g in conditions(1) for regime in ('shape','amount') for mode in MODES]
    rows=[]
    t=time.perf_counter()
    with ThreadPoolExecutor(int(os.environ.get('APEX_JOBS',10))) as pool:
        for i,r in enumerate(pool.map(control,plan)):
            rows.extend(r)
            if (i+1)%128==0:print('control',i+1,len(plan),round(time.perf_counter()-t,2),flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(R/'controls.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    x=df[(df.lag==160)&(df.family=='gradient')]
    print(x.groupby(['spectrum','treatment','mode'])[['x','TV']].agg(lambda z:z.abs().mean()).round(5).to_string())
if __name__=='__main__':
    if len(sys.argv)==1 or 'full' in sys.argv:full()
    if len(sys.argv)==1 or 'controls' in sys.argv:controls()
