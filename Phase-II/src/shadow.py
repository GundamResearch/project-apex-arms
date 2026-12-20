"""BM2. First passage by integrating out unused daughter-deme tapes."""
from gateways import *
from audit_food import tape
R0=128
R1=384
Q=1<<23
WHICH=['native','shelf','flood','front','back','spaced','polar','ancient']
WEAK=['native','front','back','spaced']
def cells():
    h=list(designs())
    # Consecutive sampling runs within a block have distinct seeds.
    out=[]
    for block in range(6):
        for low in [False,True]:
            for mode in WEAK if low else WHICH:
                j=next(i for i,d in enumerate(h) if d['block']==block and d['force']=='historic' and d['rule']==mode)
                out.append(h[j]|dict(low=low,ref=j))
    return out
def exchange(r):
    t=pathway(r['rule'])
    if not r['low']:return t
    q=t.copy();q[:,:6,6:]*=.02;q[:,6:,:6]*=.02
    return rebalance(q)
def shadow(s,r,offset,n,finish=264):
    agents=[initialize(r,i) for i in range(offset,offset+n)]
    configured(s,agents)
    assert s.cap==64 and s.clock==1 and s.d==8
    road=exchange(r)
    s.road[:]=cp.asarray(road[:,None])
    fertility=cp.zeros((finish,n,8),'u4')
    hit=cp.zeros((finish,n,2),'u2')
    qc=cp.empty((finish,n,8,len(QCOLS)),'d')
    for t in range(finish):
        s.feed(qc[t])
        fertility[t]=s.fert.reshape(n,8,4)[:,:,0]
        s.evolve()
        hit[t]=s.pop[:,6:,0]
        s.pop[:,6:,0]=0
        s.arrived[:,6:,0]=0
    a,q,h=fertility.get(),qc.get(),hit.get()
    assert np.all(a[:,:,6:]==0) and np.all(q[:,:,6:,0]==0)
    assert np.isfinite(q).all() and q[...,7:12].max()<1.e-9
    return a,h,dict(actors=q[...,:4].sum((0,1,2)).tolist(),qc=q[...,7:12].max((0,1,2)).tolist(),
                 keys=[d.seed for d in agents],n=n,cell=r,steps=finish)
def integrate(fertility,ticket,meta,check=True):
    """Rebuild probabilities and (optionally) individual Bernoulli draws on host."""
    C=64
    r=meta['cell']
    road=exchange(r)[:len(fertility)]
    lam=np.zeros(ticket.shape,float)
    for i in range(6):lam+=road[:,i,None,6:]*fertility[:,:,i,None]
    lam/=16384
    # Strict U < 1-exp(-lambda/C) with U=(j+0.5)/Q
    p=1-np.exp(-lam/C)
    steps=np.ceil(p*Q-.5).astype(np.uint32)
    with np.errstate(divide='ignore'):rate=-C*np.log1p(-(steps/Q))
    assert (rate>=0).all()
    active=np.nonzero(steps)
    n=len(active[0])
    if check:
        keys=np.array(meta['keys'],'u8')
        assert (ticket[steps==0]==0).all()
        for ix in range(0,n,4096):
            t,w,d=[v[ix:ix+4096] for v in active]
            k=keys[w,None];slot=np.arange(C,dtype='u8')[None,:]
            random=tape(k,(d[:,None]+6).astype('u8'),t[:,None].astype('u8'),slot,7001)[...,0]
            count=((random>>9)<steps[t,w,d,None]).sum(1)
            np.testing.assert_array_equal(count,ticket[t,w,d])
    real=ticket.sum(2)>0
    first=np.where(real.any(0),np.argmax(real,axis=0)+1,-1)
    hazard=rate.sum(2)
    total=hazard.cumsum(0)
    survival=np.exp(-total)
    cdf=-np.expm1(-total)
    cumulative_cont=-np.expm1(-lam.sum(2).cumsum(0))
    initial=road[:,:6,6:].sum((1,2))>0
    extinct=(fertility[:,:,:6].sum(2)==0)
    # The cylinder of this no-arrival trajectory is weighted by survival.
    pr=np.diff(np.r_[np.zeros_like(cdf[:1]),cdf],axis=0)
    assert np.max(abs(cdf[-1]-pr.sum(0)))<2e-14 and pr.min()>-1.e-15
    arrivals=cdf[-1]
    exp_step=(pr*np.arange(1,len(pr)+1)[:,None]).sum(0)
    earliest=int(np.argmax(initial)+1) if initial.any() else -1
    assert ((first<0)|((first>=earliest)&(earliest>=0))).all()
    y=dict(direct=(first>0).astype('u1'),expected=arrivals,continuous=cumulative_cont[-1],steps=first.astype('i2'),
       first_sum=exp_step,total_pressure=lam.sum((0,2)),steps_active=(hazard>0).sum(0).astype('u2'),
       fossil_dark=(initial[:,None]&extinct).sum(0).astype('u2'),barrier=len(fertility)-int(initial.sum()),
       live=~extinct[-1],raw_max=rate.max((0,2)),underflow=(survival==0).any(0))
    extra=dict(states=n,slot_checks=n*C,rounded_error=float(abs(cdf-cumulative_cont).max()),earliest=earliest,
       underflow=int(y['underflow'].sum()),peak_hazard=float(rate.max()))
    return y,extra,cdf
def trial():
    # An unselected numerical probe with forced possibilities.
    s=Simulator()
    r=next(v for v in cells() if v['rule']=='front')
    a,h,m=shadow(s,r,9000,16,finish=10)
    v,g,y=integrate(a,h,m)
    print('probe',g)
def run():
    BM2.mkdir(parents=True,exist_ok=True)
    book=cells()
    with Meter(1.1) as log:
        s=Simulator()
        for j,r in enumerate(book):
            f=BM2/f'h{j:03d}.npz';m=f.with_suffix('.json')
            if f.exists() and m.exists():
                doc=get(m);assert doc['sha']==sha(f) and doc['cell']==r
                continue
            log.active=f.stem
            st=perf_counter()
            a,h,meta=shadow(s,r,0,R0+R1)
            meta['seconds']=perf_counter()-st
            # Save just audited sufficient statistics, not the full 8-deme controller tapes.
            log.active='replay'
            v,b,c=integrate(a,h,meta)
            meta.update(b)
            with f.with_suffix('.tmp').open('wb') as fp:
                np.savez_compressed(fp,**v,cdf_mean=c.mean(1),cdf_rep=c[:,R0:].mean(1),
                    positive=tally(h),weights=a.transpose(1,2,0)[:,0:6,:][:, :,any_cross(exchange(r))],
                    admitted=h[any_cross(exchange(r))],open=np.flatnonzero(any_cross(exchange(r))))
            f.with_suffix('.tmp').replace(f)
            meta.update(sha=sha(f),all_s=perf_counter()-st)
            put(m,meta)
            if j%4==0 or j+1==len(book):
                print(j+1,len(book),r['rule'],r['low'],round(meta['seconds'],3),round(meta['all_s'],3),np.mean(v['direct']),np.mean(v['expected']),flush=True)
                if log.records:dump(BM2/'device.csv',log.records)
    put(BM2/'hardware.json',dict(device=model(),stats=log.stats()))
def tally(h):return ((h.sum(2)>0).cumsum(axis=0)>0).sum(1).astype('u2')
def se(x):return x.std(ddof=1)/np.sqrt(x.size)
def report():
    from regional import open_panel
    z=open_panel(BM,('derived','terminal','fate'))
    idx=z['plan']['derived'].index('world_arrival_step_preterminal')
    rec=[];met=[];diff=[];panel={}
    for j,r in enumerate(cells()):
        f=BM2/f'h{j:03d}.npz';m=get(f.with_suffix('.json'))
        assert m['sha']==sha(f) and m['cell']==r
        with np.load(f) as v:
            p=v['expected'];x=v['direct'].astype(float);first=v['steps'].copy()
            panel[(r['block'],r['low'],r['rule'])]=(x,p)
            base=r['ref']
            if not r['low']:
                h=z['derived'][base,:,idx]
                end=z['terminal'][base,:,:,0][:,6:].sum(1)
                full=np.where(h>=0,h,np.where(end>0,264,-1))
                np.testing.assert_array_equal(first[:R0],full)
                np.testing.assert_array_equal(z['fate'][base,:,0,4],x[:R0])
            met.append(m)
            for label,slice0 in [('first',slice(0,R0)),('transfer',slice(R0,None)),('pooled',slice(None))]:
                y=x[slice0];q=p[slice0];gap=y-q
                rec.append(dict(id=j,sample=label,**r,count=len(y),empirical=y.mean(),observed_sum=int(y.sum()),expected=q.mean(),diff=gap.mean(),
                    direct_se=se(y),integrated_se=se(q),gap_se=se(gap),theory_se=np.sqrt(np.sum(q*(1.-q)))/len(y),
                    noise=np.mean(q*(1-q)),remaining=q.var(ddof=1),machine_delta=m['rounded_error'],
                    var_factor=np.var(y)/np.var(q) if se(q)>1.e-12 else np.nan,steps_active=v['steps_active'][slice0].mean(),
                    expected_age=v['first_sum'][slice0].sum()/q.sum() if q.sum() else np.nan,
                    intensity=v['total_pressure'][slice0].mean(),blocked=int(v['barrier']),empty=v['fossil_dark'][slice0].mean()))
    for block in range(6):
        for low in (False,True):
            for h in ('front','back','spaced'):
                a,b=panel[block,low,h];c,d=panel[block,low,'native']
                # Same random keys. No assumed independence of two arrival indicators in this comparison.
                for stage,q in [('first',slice(0,R0)),('transfer',slice(R0,None)),('pooled',slice(None))]:
                    ya=(a-c)[q];yb=(b-d)[q]
                    diff.append(dict(block=block,low=low,test=h,sample=stage,versus='native',n=ya.size,
                     sim=ya.mean(),sim_se=se(ya),integrated=yb.mean(),integrated_se=se(yb),delta=(ya-yb).mean(),se=se(ya-yb)))
    table=pd.DataFrame(rec);table.to_csv(BM2/'forecast.csv',index=False)
    dump(BM2/'contrasts.csv',diff)
    stats=dict(steps=sum(x['n']*x['steps'] for x in met),n=sum(x['n'] for x in met),
           slots=sum(x['slot_checks'] for x in met),exact_first=6*len(WHICH)*R0,
           active=sum(x['states'] for x in met),seconds=sum(x['seconds'] for x in met),
           actors=np.sum([x['actors'] for x in met],axis=0).tolist(),
           underflows=sum(x['underflow'] for x in met),max_float=max(x['rounded_error'] for x in met))
    put(BM2/'totals.json',stats)
    print(stats)
    print(table[table['sample']=='transfer'].groupby(['rule','low'])[['empirical','expected','direct_se','integrated_se','machine_delta']].mean().round(5).to_string())
if __name__=='__main__':run();report()
