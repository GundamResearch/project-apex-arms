"""S. How much of the sign of a rare consumer's local gradient is identified?
Reference feeding, monotonicity, order labels and bounded perturbations.
"""
from split import *
from design import envelope
from decompose_trial import endpoint_rows
from scipy.special import softmax
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import sys
SEEDS_S=[197341523+1871*i for i in range(8)]
GRID=np.sort(np.r_[np.arange(10,96)*.01,.735])
FRAME=('source','rare','settled')
CONSTRAINTS=('free','ordered','label','local')
def sample(block):return [BASELINE] if block<0 else envelope(4,SEEDS_S[block])
def collect_shapes(m):
    """Prepare each reference resource and population state independently of its hidden split."""
    w=m.w
    cap=np.array([m.K(logit(f)-logit(w.heavy)) for f in GRID])
    natural=fixed(m)[0]
    source=.78*cap[:,:,None]*m.src
    rare=cap[:,:,None]*natural
    initial=np.full(len(GRID),.60)
    return cap,source,rare,initial
def equilibrate(a,cap,stock,n,steps=500):
    m=a.m;w=m.w;Q=a.n
    E=a.edible;A=a.reference[:Q];current=stock.copy()
    for _ in range(steps):
        r=current.reshape(len(n),Q);raw=r@E
        den=1.+n*w.interference+raw/a.cap0
        hazard=(n/den)[:,None]*A
        food=(r*safe_ratio(hazard))@E
        rate=(food/den/a.cost0)**w.selection
        n=n*(w.survival+(1.-w.survival)*rate)
        left=(r*np.exp(-hazard)).reshape(current.shape)
        b=left*m.growth/(1.+m.k*left.sum(axis=2)/cap)[:,:,None]
        current=(1.-w.immigration)*b@m.T[3]+w.immigration*cap[:,:,None]*m.src
    return current,n
def compress(a,box,indices):
    return Bounds(box.lower[indices],box.upper[indices],None,None)
def states(a,cap,source,rare,n):
    yield 'source',source,n
    yield 'rare',rare,n*0
    eq,n1=equilibrate(a,cap,rare,n)
    yield 'settled',eq,n1
def group_grad(a,Rc,N):
    """Vectorized evaluation of the scalar expressions. Positive weights required."""
    u,v,e,load,H,recovery=mass_tangent(a)
    stock=Rc.reshape(len(N),-1)
    raw=stock@a.edible;den=1.+N*a.w.interference+raw/a.cap0
    ratio=safe_ratio((N/den)[:,None]*a.reference[:a.n])
    pay=stock*ratio;U=pay@a.edible
    F=U/(a.cost0*den)
    term=(1.-a.w.survival)*F**a.w.selection
    rate=a.w.selection*term/(a.w.survival+term)
    W=rate[:,None]*a.edible*(pay/U[:,None]-stock/(a.cap0*den[:,None]))
    diff=ratio.min(1)-U/(a.cap0*den)
    C=W@(e+recovery)+rate*(raw*H/(a.cap0*den)-load)
    def value(t):return C+W@((1.-np.exp(-t))*u+(1.-np.exp(t-a.s))*v)
    assert u<0<v
    return value,W,diff,F
def setup(w):
    small=Factorization(basis(w,designs()['ends']))
    big=Factorization(basis(w,designs()['log']))
    nodes=endpoint_rows(big.m.n,big.m.G)
    np.testing.assert_allclose(small.t,big.t[nodes],atol=1.e-13)
    return small,big,nodes
def one(block,j,w,exercise=False):
    small,big,nodes=setup(w)
    bounds={k:{mode:t.bounds(mode) for mode in CONSTRAINTS} for k,t in [('two',small),('eleven',big)]}
    bounds['hidden']={key:compress(big,b,nodes) for key,b in bounds['eleven'].items()}
    rows=[];audit=[]
    for law,a in [('two',small),('eleven',big)]:
        cap,src,rare,n=collect_shapes(a.m)
        ref=a.reference
        for state,stock,num in states(a,cap,src,rare,n):
            fn,weight,safe,z=group_grad(a,stock,num)
            g0=fn(a.t)
            check=(7*j+3*block)%len(GRID)
            s=stock[check].ravel()
            actual=a.slope(s,num[check])
            np.testing.assert_allclose(g0[check],actual.value(a.s,a.t),atol=1.e-12)
            np.testing.assert_allclose(weight[check],actual.weights,atol=1.e-12)
            # The finite difference crosses a squared positive part, hence first order.
            if j<2:
                for mode in ('ordered','label','local'):
                    b=bounds[law][mode]
                    e0,base_delta,ref_error=a.verify(b,s,num[check])
                    if block<0 and state=='source':
                        lp,checks=verify_lp(b,True)
                    elif state=='rare':
                        lp,checks=verify_lp(b)
                    else:lp,checks=np.nan,0
                    if checks:assert lp<5.e-8
                    assert e0<4.e-6 and base_delta<1.e-11 and ref_error<1.e-12
                    audit.append(dict(block=block,world=j,support=law,state=state,prior=mode,f=GRID[check],
                         gradient_error=e0,rate_error=base_delta,capture_error=ref_error,lp_error=lp,programs=checks))
            for support in (['two','hidden'] if law=='two' else ['eleven']):
                low0=None;high0=None
                for mode,b in bounds[support].items():
                    lo,hi=fn(b.upper),fn(b.lower)
                    valid=weight.min(1)>-1.e-12
                    if not np.all(valid):
                        lo[~valid]=np.nan;hi[~valid]=np.nan
                    assert np.nanmax(lo-g0)<1.e-10 and np.nanmax(g0-hi)<1.e-10
                    if low0 is not None:assert np.nanmax(low0-lo)<1.e-10 and np.nanmax(hi-high0)<1.e-10
                    low0=lo;high0=hi
                    rows.append(pd.DataFrame(dict(block=block,world=j,support=support,state=state,prior=mode,f=GRID,density=num,Z=z,
                        condition=safe,weight_min=weight.min(1),reference=g0,low=lo,high=hi)))
    return pd.concat(rows,ignore_index=True),audit
def blockwise(block):
    f=R/f'b{block:02d}.csv.gz';v=f.with_suffix('.audit.csv');meta=f.with_suffix('.json')
    if f.exists() and meta.exists() and v.exists() and get(meta)['sha']==sha(f) and get(meta)['audit']==sha(v):return
    t=perf_counter()
    runs=[one(block,j,w) for j,w in enumerate(sample(block))]
    rows=pd.concat([d for d,_ in runs],ignore_index=True)
    rows.to_csv(f,index=False,compression={'method':'gzip','compresslevel':5,'mtime':0})
    dump(v,[r for _,lst in runs for r in lst])
    put(meta,dict(done=utc(),seconds=perf_counter()-t,rows=len(rows),sha=sha(f),audit=sha(v)))
def run():
    R.mkdir(exist_ok=True,parents=True)
    put(R/'plan.json',dict(seeds=SEEDS_S,f=GRID.tolist(),contexts=FRAME,priors=CONSTRAINTS))
    start=perf_counter()
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',2))) as pool:
        for i,_ in enumerate(pool.map(blockwise,range(-1,8))):print(i,perf_counter()-start,flush=True)
    put(R/'clock.json',dict(done=utc(),seconds=perf_counter()-start))
def all_data():
    z=[]
    for j in range(-1,8):
        f=R/f'b{j:02d}.csv.gz'
        assert get(f.with_suffix('.json'))['sha']==sha(f)
        z.append(pd.read_csv(f))
    a=pd.concat(z,ignore_index=True)
    a['ambiguous']=(a.low<0.)&(a.high>0.)
    a['toward_large']=a.low>0.
    a['toward_small']=a.high<0.
    a['span']=a.high-a.low
    return a
def score():
    a=all_data()
    g=a[a.block>=0]
    report_cols=['support','state','prior']
    def tabulate(f,extras=()):
        return f.groupby([*report_cols,*extras],as_index=False).agg(n=('ambiguous','size'),valid=('low','count'),min_condition=('condition','min'),avg_width=('span','mean'),median_width=('span','median'),ambiguous=('ambiguous','mean'),
                strictly_larger=('toward_large','mean'),strictly_smaller=('toward_small','mean'))
    q=tabulate(g)
    q.to_csv(R/'summary.csv',index=False);tabulate(g,['f']).to_csv(R/'by_share.csv',index=False)
    tabulate(g,['block']).to_csv(R/'by_block.csv',index=False)
    a[a.block<0].to_csv(R/'anchor.csv',index=False)
    target=g[(g.state=='source')&(g.prior=='ordered')].pivot(index=['block','world','f'],columns='support',values=['low','high','ambiguous','span'])
    v=target['span']
    assert (v.hidden-v.two).max()<1.e-10
    out=dict(S1=bool(target.ambiguous.two.mean()>.50),S2=bool(target.ambiguous.two.mean()-target.ambiguous.hidden.mean()>.15),
        S3=bool(g[(g.state=='source')&(g.prior=='local')&(g.support=='eleven')].ambiguous.mean()>.05),
        reduction=float(1.-v.hidden.mean()/v.two.mean()),unresolved=int(a.low.isna().sum()),rows=len(a))
    put(R/'decisions.json',out)
    print(q.query("state=='source'").round(5).to_string(index=False));print(out)
if __name__=='__main__':
    if 'score' not in sys.argv:run()
    score()
