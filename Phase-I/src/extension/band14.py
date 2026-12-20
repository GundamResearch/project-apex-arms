"""U14. Choose the interval midpoint by independent overlap counts. Resolve the off-grid prediction."""
from plan12 import *
import execute,measure,recovery,argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from monitor import Meter
sys.path.insert(0,str(ROOT/'publication/source'))
import overlap
PLACE=RES/'coverage14';A=RES/'gradient14'
execute.R=PLACE;measure.OUT=PLACE;measure.kk.OUT=PLACE
recovery.DST=RES/'disk_recovery/U14'
def register():
    intervals=ROOT/'publication/data/I14_intervals.csv'
    rows=readtab(intervals);choice=overlap.choose(rows)
    assert choice['n']==108 and choice['joint']==98 and abs(choice['dose']-.0879)<1.e-5
    parent=readj(A/'protocol.json')
    a,opts=parent['subjects']['G'];a=list(a);dose=choice['dose']
    a[19]=1+139./154.*dose;a[20]=1-dose
    assert abs(a[19]*154+a[20]*139-293)<1e-10
    lock=dict(design=choice,body=[a,opts],input=sha(intervals),policy=sha(ROOT/'docs/Coverage14.md'),
        parent=sha(A/'protocol.json'),engines=parent['engines'],planned=320,
        source={p.name:sha(p)for p in map(Path,[__file__,execute.__file__,measure.__file__,recovery.__file__,overlap.__file__])})
    cfg=PLACE/'protocol.json'
    if cfg.exists():assert lock==readj(cfg)
    else:writej(cfg,lock);checkpoint('U14_lock',fingerprint=sha(cfg),**choice)
    return lock
def prepare():
    t=time.perf_counter();lock=register();data=readj(A/'protocol.json')
    a,opts=lock['body'];ratio=lock['design']['dose']
    ode.lens0('4');config=[]
    for c in data['cases']:
        if c['code']not in ('P','Q'):continue
        params={**opts,**{k:c[k]for k in C}}
        with tempfile.TemporaryDirectory(dir=W,prefix='u14_')as tmp:
            blob,details=ode.build_xml(a,Path(tmp),threshold=400.,**params)
            original,opt=data['subjects']['D06']
            raw=ode.build_xml(original,Path(tmp),threshold=400.,**{**opt,**{k:c[k]for k in C}})[0]
        fn=A/'inputs'/('N_'+c['case']+'_D06')/'configuration.xml.gz'
        assert raw==gzip.decompress(fn.read_bytes())
        stat=inspect(blob)
        for side in ['Left','Right']:
            assert abs(stat[side+'MidShankJoint']/.022625-1+ratio)<1.e-9
            assert abs(stat[side+'MidThighJoint']/.02205-1-139/154*ratio)<1.e-9
            assert abs(stat[side+'MidTarsusJoint']-.01755)<1.e-10
        assert abs(stat['muscle_volume']-3.412272089296229)<1.e-8
        for mode in ('NK'if c['position']==1 else'N'):
            key=mode+'_'+c['case']+'_U'
            xml=proc(blob,mode);dest=PLACE/'inputs'/key/'configuration.xml.gz'
            dest.parent.mkdir(exist_ok=True,parents=True)
            if dest.exists():assert gzip.decompress(dest.read_bytes())==xml
            else:dest.write_bytes(gzip.compress(xml,compresslevel=4,mtime=0))
            config.append(dict(arm=mode,case=c['case'],block=c['block'],position=c['position'],key=key,body='U',dose=ratio,
                mu=c['traction'],sha256=hashlib.sha256(xml).hexdigest(),d06_ref=sha(fn),**stat))
    assert len(config)==80
    table(PLACE/'inputs.csv',config);v=dict(n=80,fingerprint=sha(PLACE/'inputs.csv'))
    target=PLACE/'schedule.json'
    if target.exists():assert v==readj(target)
    else:writej(target,v);checkpoint('U14_inputs',**v)
    print(lock['design'],len(config),round(time.perf_counter()-t,2),flush=True)
def run(workers):
    t=time.perf_counter();lock=register()
    assert sha(PLACE/'inputs.csv')==readj(PLACE/'schedule.json')['fingerprint']
    assert all(sha(EXE/(k+'.exe'))==v for k,v in lock['engines'].items())
    jobs=[]
    for r in readtab(PLACE/'inputs.csv'):
        for law,axis in itertools.product(LAWS,AXES):
            idx=law+'_'+axis;key=r['key']
            jobs.append(dict(arm=r['arm'],case=r['case'],body='U',us=50 if r['arm']=='K'else 100,mode=axis,contact=law,
                 src=(PLACE/'inputs'/key).relative_to(ROOT).as_posix(),source_sha=r['sha256'],binary=(EXE/(idx+'.exe')).relative_to(ROOT).as_posix(),
                 exe_sha=lock['engines'][idx],trial=key+'_'+idx))
    assert len(jobs)==len({k['trial']for k in jobs})==320
    assert shutil.disk_usage(W).free>5*2**30
    out=[]
    with Meter('coverage14',2.)as meter,ThreadPoolExecutor(workers)as pool:
        meter.stage='coverage'
        for f in as_completed([pool.submit(execute.solve,r)for r in jobs]):
            out.append(f.result())
            if len(out)%32==0 or len(out)==1:print('U14',len(out),sum(int(r['steps'])for r in out),round(time.perf_counter()-t,1),flush=True)
    table(PLACE/'runs.csv',sorted(out,key=lambda z:z['trial']))
    v=dict(n=len(out),steps=sum(int(q['steps'])for q in out),elapsed_s=time.perf_counter()-t,complete=sum(q['complete']for q in out),
           workers=workers,repairs=sum(q['repairs']for q in out),nonconv=sum(q['nonconv']for q in out))
    writej(PLACE/'run_summary.json',v);checkpoint('U14_run',**v);print(v,flush=True)
def audit(workers):
    design=register();base=readtab(PLACE/'inputs.csv');t0=time.perf_counter()
    with Meter('coverage14_review',1.)as meter,ThreadPoolExecutor(min(workers,4))as pool:
        meter.stage='verify'
        posts=list(pool.map(measure.control,[v['key']for v in base]))
        for (cell,wins,trials,paths,checks),old in zip(posts,base):
            assert cell['cell']=='U'and old['arm']==cell['arm']and old['case']==cell['case']
            for q in [cell,*wins,*trials]:q['block']=int(old['block'])
        stat,wins,trials,paths,systems=zip(*posts)
        rv=PLACE/'review';table(rv/'cells.csv',stat)
        allrows=[q for values in trials for q in values];table(rv/'endpoints.csv',allrows)
        for name,s in [('windows',wins),('paths',paths),('kkt',systems)]:
            y=[item for inner in s for item in inner]
            if y:table(rv/(name+'.csv'),y)
        mx=None
        if y:
            mx={k:max(r[k]for r in y)for k in ['before','fixed','err_native','bvls','delta','symmetry','K','b','free','frozen']}
            assert mx['fixed']<5e-11 and mx['err_native']<1e-9 and mx['bvls']<1e-7 and max(mx[k]for k in ['delta','symmetry','K','b','free','frozen'])<1e-6
        problems=[(PLACE,'_'.join([r['arm'],r['case'],r['cell'],r['law'],r['axis']]),10.)for r in allrows if r['nonconv']]
        meter.stage='diagnostic'
        info=list(pool.map(recovery.check,itertools.product(problems,['passive','extended'])))
    retry=dict(group='coverage',rows=info,n=len(info),steps=sum(q['steps']for q in info))
    writej(RES/'disk_recovery/coverage.json',retry)
    v=dict(cells=80,trials=len(allrows),steps=sum(q['steps']for q in allrows),seconds=sum(q['observed_s']for q in allrows),
        complete=sum(r['complete']for r in allrows),checked=len(y),maxima=mx,nonconv=len(problems),paths=sum(len(r)for r in paths),
        axis_gap=max(r['axis_gap']for r in stat),route=sum(r['route']for r in allrows),elapsed=time.perf_counter()-t0)
    assert v['steps']==readj(PLACE/'run_summary.json')['steps']
    writej(rv/'summary.json',v);checkpoint('U14_audit',**v);print(v,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run','audit','all','solve']);p.add_argument('--threads',type=int,default=4)
    op=p.parse_args()
    if op.mode in ('prepare','all'):prepare()
    if op.mode in ('run','all','solve'):run(op.threads)
    if op.mode in ('audit','all','solve'):audit(op.threads)
