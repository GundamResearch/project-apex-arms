"""BP7. Swept-jaw trials, ghost intervention, and additional community controls."""
from sparse_sweep import *
from regional import trim
import json
MAIN=BP7/'base'
TEST=BP7/'stress'
ARMS=dict(off=(0,False),bare=(0,True),upper=(2,True),medium=(5,True),liberal=(6,True),watch=(8,True),widewatch=(9,True))
BATCH0=512
TAGS=['no_placement','no_skull','no_open','no_inward','no_exit','both','paid','sum_ok']
def lineup(extra=False):
    for i,(setting,obj,gap) in enumerate([(j,c,False) for j in [0,1269,1825] for c in ('trunk','broad')]+[(1825,'trunk',True)]):
        base=first_setting(setting,(3160 if not extra else 3180)+i)|dict(case=obj,test=i,control='gap' if gap else 'none',rival='off')
        if not extra:
            for k,(m,u) in ARMS.items():yield base|dict(arm=k,mode=k,use='on' if u else 'off',filter=m)
        if extra:
            for name,patch in dict(both=dict(rival='same'),fixed=dict(guild='H0'),voluntary=dict(agency='conditional'),
                                lower_sd=dict(relax=.45),slow=dict(transfer='physical')).items():
                if name in ('lower_sd','slow') and (setting==0 or (not gap and obj!='broad')):continue
                for k in ('bare','upper','medium','liberal'):
                    if k=='bare' and name in ('lower_sd','slow'):continue
                    for on in (True,False):
                        if not on and name!='both' and k!='medium':continue
                        # Off entries without the rival are a common reference for all modes, including upper.
                        mode=ARMS[k][0]
                        yield base|patch|dict(arm=name,mode=k,use='on' if on else 'off',filter=mode)
def collect(s,h,n,frequency,offset=0):
    t=perf_counter()
    w=initialize(s,h,n,offset)
    s.store_events((1048576 if frequency else 0),frequency or 1)
    res=s.run(TICKS_BK,keep=True,visit=(ep:=Endpoints(s)))
    counts,event=s.export()
    cost=perf_counter()-t
    cert=counts[...,5]
    if h['filter']>3 and h['filter']<7 and h['agency']=='obligate':
        np.testing.assert_array_equal(counts[...,6],cert)
    if h['filter']>=7:assert counts[...,6].sum()==0
    if h['rival']=='off':assert counts[...,1,:].sum()==0
    if h['use']=='off':assert counts[...,0,:].sum()==0
    np.testing.assert_array_equal(counts[TICKS_BK,:,:,0,6],res['snapshot'][...,FIELDS['focal.held']])
    np.testing.assert_array_equal(counts[TICKS_BK,:,:,1,6],res['snapshot'][...,FIELDS['rival.held']])
    if len(event):
        assert frequency and (event[:,11]<s.cap).all()
        assert np.all(event[:,26]==h['filter'])
    rec,err=account_all(s,res)
    out=trim(s,res,[FIELDS[c] for c in TRAJECTORY],())|rec|dict(derived=ep.out)
    trace=np.stack([counts[a:b].sum((0,2),dtype='u4') for a,b in zip(CUTS,CUTS[1:])],1)
    anycert=cert.sum(2)>0
    lives=np.where(anycert.any(0),anycert.argmax(0),-1)
    rt=np.array(s.runtime)
    early=cert.sum(2,dtype='u4').transpose(1,0,2)
    assert np.array_equal(trace[:,:,:,5].sum(1),early.sum(1))
    out.update(stage_counts=trace,first=lives.astype('i2'),certified=early,events=event,passes=rt.astype('u4'))
    q=res['qc']
    meta=dict(start=w[0].seed,end=w[-1].seed,max_err=q[...,7:12].max((0,1,2)).tolist(),
       breeders=q[...,:4].sum((0,1,2)).tolist(),check=max(err.values()),gpu_s=cost,all_s=perf_counter()-t,
       rep=n,n=n,steps=264,capacity=64,turns=24,requests=int(rt[:,0].sum()),replays=int(rt[:,1].sum()),maximum=int(rt[:,1].max()),
       checks=int(trace[...,:6].sum()),qualified=int(cert.sum()),recorded=len(event),interval=frequency)
    return out,meta
def plan(extra):
    h=list(lineup(extra));n=128 if extra else BATCH0
    return dict(cells=[dict(cell=j,label=v) for j,v in enumerate(h)],rep=n,ticks=TICKS_BK,
        history=TRAJECTORY,columns=ALL,regions=KEYS,derived=Endpoints.names,cuts=CUTS.tolist(),effects=TXNAMES,
        fate=FATES,bounds=EDGES,coordinates=GEN2,source=sha(ht.OB/'grid/design.json'),event=DETAIL,
        counts=TAGS,interval=128,warp=1)
def run(extra=False):
    path=TEST if extra else MAIN
    path.mkdir(exist_ok=True,parents=True)
    book=plan(extra);h=[v['label'] for v in book['cells']]
    form=path/'plan.json'
    if form.exists():assert get(form)==json.loads(json.dumps(book))
    else:put(form,book)
    sig=sha(form)
    order=sorted(range(len(h)),key=lambda i:h[i]['case'])
    start=perf_counter()
    with Meter(.7) as log,ThreadPoolExecutor(1) as pool:
        job=None;s=None
        for count,j in enumerate(order):
            a=path/f'p{j:04d}.npz';b=a.with_suffix('.json')
            if a.exists() and b.exists():
                meta=get(b);assert meta['design']==sig and meta['sha']==sha(a)
                continue
            log.active=a.stem
            r=h[j]
            if s is None or s.case!=r['case']:s=Replay(r['case'],warp=1)
            frequency=book['interval'] if (not extra and r['filter']>3) else 0
            out,meta=collect(s,r,book['rep'],frequency)
            meta.update(design=sig,cells=[j])
            if job:job.result()
            job=pool.submit(checkpointer,a,meta,out)
            print(path.name,count+1,len(h),j,r['arm'],r['mode'],r['id'],r['case'],round(meta['gpu_s'],2),
                  meta['checks'],meta['qualified'],meta['recorded'],round(perf_counter()-start,1),flush=True)
            if log.records:dump(path/('device_'+log.stamp.replace(':','-')+'.csv'),log.records)
        if job:job.result()
    put(path/('run_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
if __name__=='__main__':run();run(True)
