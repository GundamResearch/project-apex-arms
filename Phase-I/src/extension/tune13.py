"""Screen -> select -> freeze -> transfer. One integration per unique policy × condition."""
from plan13 import *
from concurrent.futures import ThreadPoolExecutor,as_completed
from monitor import Meter
from box_review import trace
from functools import lru_cache
def sched(stage,lock):
    prev=T/'selection.json'
    if stage=='pilot':picks={b:list(range(129))for b in CELLS}
    elif stage=='choose':picks=readj(T/'shortlist.json')
    else:picks=readj(prev)
    rows=[];jobs={};cfg=[]
    subset=stage if stage in ('pilot','choose')else 'test'
    for c in lock['settings'][subset]:
        if stage=='half' and (c['position']!=1 or c['case'][0]!='P'):continue
        if stage=='free' and c['position']!=1:continue
        for b in ('SR' if stage=='half'else CELLS):
            if stage in ('pilot','choose'):policies={f'c{x:03d}':x for x in picks[b]}
            else:
                policies={'S4':0,'own':picks[b]}
                if stage=='test'and b in 'SR':policies['swap']=picks[{'R':'S','S':'R'}[b]]
            for tag in ('HK'if stage=='half'else 'F'if stage=='free'else'N'):
                for name,index in policies.items():
                    key=f"{stage}_{tag}_{c['case']}_{b}_{index:03d}"
                    rows.append(dict(stage=stage,intervention=tag,case=c['case'],block=c['block'],position=c['position'],cell=b,policy=name,vector=index,key=key))
                    if key in jobs:continue
                    xml=material(subset,c['case'],b,index,tag);fingerprint=digest(xml)
                    assert b'IntegrationStepSize='in xml
                    cfg.append(dict(key=key,sha256=fingerprint))
                    dest=T/'inputs'/key;dest.mkdir(exist_ok=True,parents=True)
                    target=dest/'configuration.xml.gz'
                    if target.exists():assert gzip.decompress(target.read_bytes())==xml
                    else:target.write_bytes(gzip.compress(xml,compresslevel=3,mtime=0))
                    jobs[key]=[]
                    for g,m in itertools.product(LAWS,['local']if stage in ('pilot','free')else AXES):
                        binary=g+'_'+m
                        jobs[key].append(dict(key=key,stage=stage,tag=tag,case=c['case'],block=c['block'],body=b,vector=index,
                            mode=m,contact=g,source_sha=fingerprint,exe_sha=lock['solver'][binary],us=50 if tag in 'HK' else 100,
                            seconds=2.25 if stage=='pilot' else 10.,binary=(EXE/(binary+'.exe')).relative_to(ROOT).as_posix(),trial=key+'_'+binary))
    dest=T/'plan';table(dest/(stage+'.csv'),rows);table(dest/(stage+'_inputs.csv'),cfg)
    jobs=[q for values in jobs.values()for q in values]
    assert len(rows)*(2 if stage in ('pilot','free')else 4)==lock['budgets'][stage]
    desc=dict(cases=sha(dest/(stage+'.csv')),inputs=sha(dest/(stage+'_inputs.csv')),jobs=len(jobs),upper=lock['budgets'][stage])
    saved=dest/(stage+'.json')
    if saved.exists():assert readj(saved)==desc
    else:writej(saved,desc);checkpoint('transfer13_'+stage+'_lock',**desc)
    return jobs,rows
def solve(job):
    d=T/'runs'/job['trial'];path=d/'meta.json'
    d.mkdir(exist_ok=True,parents=True)
    if path.is_file():
        old=readj(path)
        assert all(old[k]==v for k,v in job.items())
        return old
    t0=time.perf_counter()
    us=job['us'];box=job['contact']=='box';local=job['mode']=='local';seconds=job['seconds'];stage=job['stage']
    xml=gzip.decompress((T/'inputs'/job['key']/'configuration.xml.gz').read_bytes())
    assert digest(xml)==job['source_sha']
    with tempfile.TemporaryDirectory(dir=W,prefix='t13_')as tmp:
        w=Path(tmp);(w/'src.xml').write_bytes(xml)
        motion=local and stage in ('test','free','half')
        if motion:(w/'trace.flag').write_text(str(int(5000//us)))
        env=dict(os.environ,APEX_CONE_EPS='1e-11',APEX_BOX_FULL='1');env.pop('APEX_BOX_PASSIVE',None)
        p=subprocess.run([ROOT/job['binary'],'-c','src.xml','--simulationTimeLimit',str(seconds),'--runTimeLimit','2'],
                         cwd=w,capture_output=True,env=env,timeout=900)
        log=p.stdout+p.stderr;(d/'solver.log').write_bytes(log)
        assert p.returncode==0,(job,log[-300:])
        report={a:float(b)for a,b in readtab(w/'summary.csv')[0].items()}
        bins=readtab(w/'bins.csv')
        assert len(bins)==int(report['steps'])//(250000//us)
        (d/'bins.csv.gz').write_bytes(gzip.compress((w/'bins.csv').read_bytes(),compresslevel=3,mtime=0))
        invalid=sum(len(p.read_text().splitlines())for p in w.glob('*_invalid.txt'))
        nc=0;res=0.;repairs=0
        if box:
            rec=readtab(w/'box.csv');repairs=len(rec);assert repairs==log.count(b'LCP internal error')
            (d/'box.csv').write_bytes((w/'box.csv').read_bytes())
            if repairs:
                for name in ['events.bin','systems.bin']:
                    (d/(name+'.gz')).write_bytes(gzip.compress((w/name).read_bytes(),compresslevel=2,mtime=0))
                res=max(float(a['repaired'])for a in rec)
                assert res<=1.e-12 and max(float(a['after_free'])for a in rec)<=1.e-7
        else:
            disk=readtab(w/'disk.csv')[0]
            nc=int(disk['nonconv']);res=float(disk['relative_residual'])
            (d/'disk.csv').write_bytes((w/'disk.csv').read_bytes())
        peak=max(report[f'peak{j}']for j in range(6))
        complete=bool(report['time_s']>=seconds-us*2.e-8 and not report['invalid'] and b'Failed'not in log)
        upright=bool(report['min_z']>=2 and report['max_sin_pitch']<.38 and report['min_vx']>0 and report['max_abs_y']<=1.05)
        speed=abs(report['mean_mps']/5.56-1.)<=.03
        valid=complete and upright and speed and not invalid and not nc
        if motion and ((valid and peak<=100. and stage!='free')or (stage in ('test','free')and job['case']=='P01')):
            z=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
            layout=(w/'layout.txt').read_text().splitlines()
            names=[x.split()[1]for x in layout if x.startswith('body ')]
            bones=[x.split()[1]for x in layout if x.startswith('shaft ')]
            trace(d,z,names,bones)
        extra={}
        for sec in (1,2,5,10):
            for k in range(3):
                extra[f's{k}_{sec}']=max(float(r[f's{j}'])for r in bins[:sec*4]for j in (k,k+3))if len(bins)>=4*sec else None
        row=dict(**job,**report,**extra,peak=peak,complete=complete,upright=upright,speed_ok=speed,abort=b'Failed due to contact abort'in log,
            comparable=valid,qualified=valid and peak<=100.,repairs=repairs,matrix=box,route=invalid,nonconv=nc,residual=res,
            bins=len(bins),elapsed_s=time.perf_counter()-t0)
    writej(path,row);return row
def rank(stage,rows):
    by=collections.defaultdict(list)
    for r in rows:by[r['key']].append(r)
    candidates=collections.defaultdict(list)
    for key,a in by.items():
        assert len(a)==(2 if stage=='pilot' else 4)
        b=a[0]['body'];i=a[0]['vector']
        ok=all(r['comparable'] for r in a)
        peak=max(r['peak']for r in a)if ok else 400.
        cost=max(r['mechanical_J']/(r['travel_m']*r['mass_kg'])for r in a)if ok else 20.
        candidates[b,i].append((int(ok and peak<=100.),int(ok),peak,cost))
    scores=[]
    for (b,i),group in sorted(candidates.items()):
        assert len(group)==(2 if stage=='pilot'else 8)
        q=np.array(group);y,z=map(int,q[:,:2].sum(0))
        scores.append(dict(cell=b,vector=i,qualified=y,valid=z,penalized_peak=float(q[:,2].mean()),penalized_cost=float(q[:,3].mean())))
    def priority(r):return (-r['qualified'],-r['valid'],r['penalized_peak'],r['penalized_cost'],r['vector'])
    picked={}
    for b in CELLS:
        rankings=sorted([r for r in scores if r['cell']==b and (stage!='pilot'or r['vector']!=0)],key=priority)
        assert len(rankings)==(128 if stage=='pilot'else 12)
        picked[b]=[0]+[r['vector']for r in rankings[:11]] if stage=='pilot' else rankings[0]['vector']
    table(T/(stage+'_ranking.csv'),scores)
    f=T/('shortlist.json' if stage=='pilot' else 'selection.json')
    if f.exists():assert readj(f)==picked
    else:writej(f,picked);checkpoint('transfer13_freeze_'+stage,sha=sha(f),selected=picked)
    print(stage,picked,flush=True)
    return picked
def run(stages,workers):
    lock=register()
    for name,h in lock['solver'].items():assert sha(EXE/(name+'.exe'))==h
    for stage in stages:
        assert shutil.disk_usage(str(T)).free>8*1024**3
        t=time.perf_counter();rows=[];jobs,labels=sched(stage,lock);planned=len(jobs)
        done=T/(stage+'_summary.json')
        if done.exists():
            assert readj(done)['n']==planned
            print(stage,'cached',planned,flush=True);continue
        print(stage,'jobs',planned,flush=True);cached=sum((T/'runs'/q['trial']/'meta.json').is_file() for q in jobs)
        with Meter('transfer13_'+stage,2.)as meter,ThreadPoolExecutor(workers)as pool:
            meter.stage=stage
            for q in as_completed([pool.submit(solve,j)for j in jobs]):
                rows.append(q.result());n=len(rows)
                if n%128==0 or n in (1,8,32) or n==planned:
                    obj=dict(n=n,steps=sum(int(r['steps']) for r in rows),elapsed=round(time.perf_counter()-t,2))
                    print(stage,obj,flush=True)
                    if n%512==0:checkpoint('transfer13_'+stage+'_batch',**obj)
        rows.sort(key=lambda r:r['trial'])
        table(T/(stage+'_runs.csv'),rows)
        if stage in ('pilot','choose'):rank(stage,rows)
        s=dict(n=planned,labels=len(labels),steps=sum(int(r['steps'])for r in rows),complete=sum(r['complete']for r in rows),reported_s=sum(r['time_s']for r in rows),
               repairs=sum(r['repairs']for r in rows),nonconv=sum(r['nonconv']for r in rows),route=sum(r['route']for r in rows),
               cached=cached,elapsed=time.perf_counter()-t,workers=workers)
        writej(done,s);checkpoint('transfer13_'+stage,**s);print(stage,s,flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--threads',type=int,default=29);q.add_argument('--stages',nargs='+',default=['pilot','choose','test','half','free'])
    options=q.parse_args();run(options.stages,options.threads)
