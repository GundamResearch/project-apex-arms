"""CH2. A crossed experiment on allocation, memory, competitors and prey response."""
from evasion import *
from axis_panel import compact,design_cf
GRID_CH={'reference':{},'unbiased':dict(z=0.),'reversed':dict(z=-.8),'fixed':dict(sigma=0.),
 'slow':dict(sigma=.016),'fast':dict(sigma=.16),'flip':dict(regime='flip'),
 'soft':dict(extras=dict(contrast=.75)),'fee05':dict(fee=.05),'fee20':dict(fee=.20),
 'no_rivals':dict(guild='H'),'fixed_rivals':dict(guild='HR0'),
 'isolated':dict(mode='isolated'),'free':dict(mode='free'),'herd8':dict(extras=dict(herd=8.)),
 'herd50':dict(extras=dict(herd=50.)),'early':dict(early=2.),'neutral':dict(drift=1.),
 'scarce':dict(rich=.82),'wide':dict(start='wide'),'abundant':dict(food='usual'),'dry':dict(force='dry'),
 'silent':dict(mask=True),
 'binary':dict(binary=True,sigma=0.),'switching':dict(binary=True,sigma=0.,reverse=.020),
 'split':dict(binary=True,sigma=0.,z=0.)}
def design_ch(group):
    assert group in ('main','stress') and len(GRID_CH)==26
    b=design_cf()
    ctx=group=='main'
    items=[condition_ch()] if ctx else [condition_ch(key,251,**v) for key,v in GRID_CH.items()]
    sources=b['source']|{k:sha(ROOT/'src'/k) for k in ['evasion.py','evasion.h','evasion_panel.py','interference_panel.py',
        'axis_panel.py','randomeco.h','handling.h','bounded.py','community.py','transmission.py','deployment.py'] if (ROOT/'src'/k).is_file()}
    return dict(block=group,cells=items,policies=KINDS if ctx else ['active','paid_B','silent_F'],links=LINK,
        width=512,n=4096 if ctx else 2048,regions=list(KEYS),code=sources,inputs=b['inputs'],source=sha(CH/'check.json'),
        genes=GENE_NAMES,transfer=MARKET,indices=ACCOUNT,guilds=['grazer','browser'],channels=TXNAMES,claims=LOG_FIELDS,
        windows=SLICES,steps=264,turns=24,seed=SEED,cap=64)
def file_ch(group,i,mode,link,off):
    return CH/group/f's{i:02d}_{mode}_{link}_{off:04d}.npz'
def validate_ch(h,x,m,count,off):
    assert m['policy_ch'] in KINDS and m['link'] in LINK
    assert m['policy']=='enabled' and m['key']==off
    validate_cc(h,x,m,off,count)
    assert np.max(abs(x['end']-x['start']-x['contributions'][...,5]))<1.e-9
    assert np.max(abs(x['contributions'][...,:5].sum(2)-x['contributions'][...,5]))<1.e-9
    assert np.isfinite(x['evo']).all()
    np.testing.assert_array_equal(x['out_persistence'],x['terminal'][:,:,0].sum(1)>0)
    np.testing.assert_allclose(x['evo'][...,:3].sum(-1),x['evo'][...,8],rtol=0.,atol=5.e-14)
    assert np.isclose(m['ch']['strikes'],x['evo'][:,3,:,6].sum()*264,rtol=0.,atol=1.e-5)
    assert np.isclose(m['ch']['units'],x['evo'][:,3,:,7].sum()*264,rtol=0.,atol=1.e-5)
    assert m['ch']['observed']<=m['ch']['local']
    if h['binary']:assert not x['evo'][...,1].any()
    if not h['binary'] and h['sigma']==0.:
        assert np.max(abs(x['evo'][...,2:5]))<5.e-14
def process_ch(group):
    plan=design_ch(group)
    out=CH/group;out.mkdir(exist_ok=True,parents=True)
    f=out/'design.json'
    if f.exists():
        old=get(f);plan['source']=old['source'] # QA timing is machine specific
        assert old==json.loads(json.dumps(plan))
    else:put(f,plan)
    sig=sha(f);size=plan['width']
    total=plan['n']*len(plan['cells'])*2*len(plan['policies'])
    done=fresh=0;t=perf_counter();s=None;task=None
    with Meter(1.) as meter,ThreadPoolExecutor(1) as service:
        for off in range(0,plan['n'],size):
            for j,h in enumerate(plan['cells']):
                for p,a in product(plan['policies'],LINK):
                    done+=size
                    target=file_ch(group,j,p,a,off);side=target.with_suffix('.json')
                    if target.exists() and side.exists():
                        m=get(side);assert m['sha']==sha(target) and m['design']==sig and m['cell']==j
                        continue
                    if s is None:s=Escape()
                    meter.active=target.stem
                    z,m=invoke_ch(s,h,p,a,size,off)
                    keep=compact(z)|{k:z[k] for k in ('evo','prey_term','series_ch')}
                    m.update(design=sig,cell=j,arithmetic='CUDA binary64')
                    validate_ch(h,keep,m,size,off)
                    if task:task.result()
                    task=service.submit(checkpointer,target,m,keep)
                    fresh+=size
                    if fresh==size or done%(size*2)==0 or done==total:
                        print(group,done,total,j,p,a,round(m['all_seconds'],3),round(perf_counter()-t,2),flush=True)
                        if meter.records:dump(out/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
                    del z
        if task:task.result()
        if meter.records:dump(out/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
    if fresh:put(out/('timing_'+meter.stamp.replace(':','-')+'.json'),dict(model=model(),fresh=fresh,seconds=perf_counter()-t,stats=meter.stats()))
if __name__=='__main__':
    for group in sys.argv[1:] or ('main','stress'):process_ch(group)
