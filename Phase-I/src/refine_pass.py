"""Conditional falsification test. Only existing positives and their matched controls. No tuning."""
from box_review import *
import path_audit as pa
sys.path.insert(0,str(ROOT/'tests'))
import box_kkt as kk
phase='refine'
policy='末轮步长.md'
positive=True
equivalent=False
step_panel=[50,25]
R=RES/phase
kk.OUT=R
CASES=['P00','P04','P10','P20','P21','P24','P25','P26','P28','P32']
def source(case,k):
    return ('final_cross' if case=='P00' else 'joint_check'),('Stan-H0' if k=='Stan' else 'RC3B-H0' if case=='P00' else 'RC3B-T2')
def plan():
    jobs=[];orig=[]
    for code in CASES:
        for body in ['RC3B','Stan']:
            st,k=source(code,body)
            was=next(row for row in readtab(RES/'solver_review/analysis'/(st+'.csv')) if row['key']==k and row['case']==code and row['control']=='S4')
            if body=='RC3B':assert (was['strict']=='True')==positive
            orig.append(dict(body=body,key=k,case=code,us=100,comparable=was['comparable']=='True',qualified=was['qualified']=='True',strict=was['strict']=='True',peak=float(was['peak'])))
            for us in step_panel:
                ids=[]
                for g,m in itertools.product(['box','disk'],['published','local']):
                    p=RES/st/'ode'/f'{k}_{code}_{g}_{m}'
                    exe=ENG/(m+'.exe') if g=='box'else ROOT/'third_party'/f'multirate_disk_{m}.exe'
                    sid=CODE(gzip.decompress((p/'configuration.xml.gz').read_bytes()));ids.append(sid)
                    jobs.append(dict(group=st,body=body,key=k,case=code,us=us,contact=g,mode=m,src=p.relative_to(ROOT).as_posix(),
                               source_sha=sid,binary=exe.relative_to(ROOT).as_posix(),exe_sha=sha(exe),trial=f'{code}_{body}_{us}_{g}_{m}'))
                assert len(set(ids))==1
    v=dict(jobs=sorted(jobs,key=lambda a:a['us']if phase.startswith('edge')else -a['us']),original=orig,policy=sha(ROOT/'docs'/policy))
    if phase.startswith('edge'):v['spring_damping']=equivalent
    f=R/'protocol.json'
    if not f.exists():writej(f,v);checkpoint(phase+'_lock',sha=sha(f),n=len(jobs))
    else:assert v==readj(f)
    return v
def solve(job):
    dest=R/'runs'/job['trial'];dest.mkdir(exist_ok=True,parents=True)
    us=job['us'];box=job['contact']=='box';local=job['mode']=='local'
    raw=gzip.decompress((ROOT/job['src']/'configuration.xml.gz').read_bytes())
    assert CODE(raw)==job['source_sha']
    if equivalent:
        assert raw.count(b' ERP="0.2"')==raw.count(b' CFM="1e-10"')==1
        raw=raw.replace(b' ERP="0.2"',b' SpringConstant="20000000000000"').replace(b' CFM="1e-10"',b' DampingConstant="8000000000"')
    xml,num=re.subn(rb' IntegrationStepSize="[^"]+"',f' IntegrationStepSize="{us/1e6:.17g}"'.encode(),raw)
    assert num==1
    stamp=CODE(xml+job['exe_sha'].encode()+job['trial'].encode())
    meta=dest/'meta.json'
    if meta.exists() and readj(meta)['fingerprint']==stamp:return readj(meta)
    t0=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=W,prefix='rf_')as tmp:
        w=Path(tmp);(w/'src.xml').write_bytes(xml)
        if local:(w/'trace.flag').write_text(str(int(5000//us)))
        env=dict(os.environ,APEX_CONE_EPS='1e-11',APEX_BOX_FULL='1')
        env.pop('APEX_BOX_PASSIVE',None)
        p=subprocess.run([ROOT/job['binary'],'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=w,capture_output=True,env=env,timeout=1950)
        log=p.stdout+p.stderr;(dest/'solver.log').write_bytes(log)
        assert p.returncode==0,(job,log[-400:])
        report={a:float(b)for a,b in readtab(w/'summary.csv')[0].items()}
        invalid=sum(len(p.read_text().splitlines()) for p in w.glob('*_invalid.txt'))
        nc=0;res=0.;repairs=0
        if box:
            rec=readtab(w/'box.csv')
            repairs=len(rec);assert repairs==log.count(b'LCP internal error')
            (dest/'box.csv').write_bytes((w/'box.csv').read_bytes())
            if repairs:
                for name in ['events.bin','systems.bin']:
                    (dest/(name+'.gz')).write_bytes(gzip.compress((w/name).read_bytes(),compresslevel=2,mtime=0))
                res=max(float(a['repaired']) for a in rec)
                assert res<=1.e-12 and max(float(a['after_free']) for a in rec)<=1.e-7
        else:
            disk=readtab(w/'disk.csv')[0]
            nc=int(disk['nonconv']);res=float(disk['relative_residual'])
            (dest/'disk.csv').write_bytes((w/'disk.csv').read_bytes())
        peak=max(report[f'peak{j}'] for j in range(6))
        complete=bool(report['time_s']>=10-us*2.e-8 and not report['invalid'] and b'Failed' not in log)
        upright=bool(report['min_z']>=2. and report['max_sin_pitch']<.38 and report['min_vx']>0 and report['max_abs_y']<=1.05)
        speed=abs(report['mean_mps']/5.56-1.)<=.03
        valid=complete and upright and speed and not invalid and not nc
        if local:
            z=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
            layout=(w/'layout.txt').read_text().splitlines()
            names=[x.split()[1]for x in layout if x.startswith('body ')]
            bones=[x.split()[1]for x in layout if x.startswith('shaft ')]
            if valid and peak<=100.:trace(dest,z,names,bones)
            np.savez_compressed(dest/'sample.npz',time=z[:,0],trunk=z[:,1:274].reshape(-1,21,13)[:,names.index('Trunk'),:3],stress=z[:,274:280],grf=z[:,280:290])
        row=dict(**job,**report,fingerprint=stamp,config=CODE(xml),peak=peak,complete=complete,upright=upright,speed_ok=speed,
                 comparable=valid,qualified=valid and peak<=100.,repairs=repairs,matrix=box,route=invalid,nonconv=nc,residual=res,elapsed_s=time.perf_counter()-t0)
    writej(meta,row);return row
def check(rows):
    allchecks=[z for r in rows if r['repairs']for z in kk.trial(('runs',r['trial']))]
    assert len(allchecks)==sum(r['repairs']for r in rows)
    if allchecks:
        q={k:max(z[k]for z in allchecks)for k in ['before','fixed','err_native','bvls','delta','symmetry','K','b','free','frozen']}
        assert q['fixed']<5.e-11 and q['err_native']<1.e-9 and q['bvls']<1.e-7 and max(q[k]for k in ['delta','symmetry','K','b','free','frozen'])<1.e-6,q
        table(R/'independent.csv',allchecks);writej(R/'independent.json',dict(n=len(allchecks),max=q))
    return len(allchecks)
def run(threads):
    t=time.perf_counter();p=plan()
    groups=[];routes=[];rows=[]
    with Meter(phase,1.) as meter,ThreadPoolExecutor(threads)as pool:
        meter.stage='steps'
        for i,job in enumerate(as_completed([pool.submit(solve,q) for q in p['jobs']])):
            rows.append(job.result())
            if (i+1)%8==0:
                print(phase,i+1,'seconds',round(time.perf_counter()-t,1),'steps',sum(int(r['steps'])for r in rows),flush=True)
                table(R/'runs.csv',sorted(rows,key=lambda r:r['trial']))
        meter.stage='verify'
        rows.sort(key=lambda r:r['trial'])
        repaired=check(rows)
        for x in p['original']:
            groups.append(x)
            for us in step_panel:
                v=[r for r in rows if r['body']==x['body']and r['case']==x['case']and r['us']==us]
                assert len(v)==4 and len(set(r['config'] for r in v))==1
                for g in ['box','disk']:
                    a,b=[r for r in v if r['contact']==g]
                    if a['complete']and b['complete']:assert abs(a['travel_m']-b['travel_m'])<1.e-8
                passed=all(a['qualified'] for a in v);strict=passed
                if passed:
                    for r in v:
                        if r['mode']!='local':continue
                        z,by,_,data=pa.audit(r['trial'],(ROOT/r['src'],R/'runs'/r['trial']),48,False,True)
                        q=data[data[:,10]>0];old=q[q[:,8]<=0];delta=old[:,8]-old[:,7]
                        z.update(trial=r['trial'],old_worse=len(np.unique(old[delta>.005,0])),lost_clearance=len(np.unique(q[(q[:,8]>0)&(q[:,7]<0),0])))
                        assert 2000<=z['T']<=2001
                        routes.append(z);table(R/'routes'/(r['trial']+'.csv'),by)
                        strict &= not(z['frames_with_new'] or z['old_worse'] or z['lost_clearance'])
                groups.append(dict(body=x['body'],key=x['key'],case=x['case'],us=us,comparable=all(r['comparable'] for r in v),
                                   qualified=passed,strict=bool(strict),peak=max(a['peak']for a in v)))
    if routes:table(R/'routes.csv',routes)
    table(R/'cells.csv',groups)
    counts=[]
    for body in ['RC3B','Stan']:
        for step in [100,*step_panel,0]:
            vals=[r for r in groups if r['body']==body and (step==0 or r['us']==step)]
            ok=lambda c,k:all(r[k]for r in vals if r['case']==c)
            counts.append(dict(body=body,us=step,anchor=ok('P00','strict') if 'P00'in CASES else None,**{k:sum(ok(c,k)for c in CASES if c!='P00')for k in ['comparable','qualified','strict']}))
    s=dict(n=len(rows),steps=sum(int(a['steps'])for a in rows),complete=sum(r['complete']for r in rows),repairs=repaired,
           nonconv=sum(r['nonconv']for r in rows),routes=len(routes),seconds=time.perf_counter()-t,counts=counts)
    if phase.startswith('edge'):
        s.pop('counts')
        s.update(spring_damping=equivalent,strict=sum(r['strict']for r in groups if r['us']!=100))
    writej(R/'summary.json',s);checkpoint(phase,**s);print(s)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--threads',type=int,default=26)
    run(a.parse_args().threads)
