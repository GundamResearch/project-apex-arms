"""Re-solve ODE's original fixed rectangular friction bounds only on early LCP exits.
Preserve both analyses. The command never modifies a source result.
"""
from common import *
from concurrent.futures import ThreadPoolExecutor,as_completed
import itertools,gzip,subprocess,tempfile,re,argparse,collections
from monitor import Meter
import feedback as fb
OUT=RES/'solver_review'
ENG=ROOT/'build/boxfix'
STUDIES=['joint_check','final_cross','respace_holdout','tc_holdout','factorial','feedback_cross']
OLDER=['respace','trichannel','assembly','medulla','clearance','challenges','concepts','controllers','concept_controls','allocation','rings','size_trials','balance','fullbody','survivors','robust','feedback','mass_match','mu_followup']
CODE=lambda p:hashlib.sha256(p).hexdigest()
def index(phase):
    studies=STUDIES if phase=='main'else OLDER
    rows=readtab(OUT/'prior.csv')
    jobs=[]
    for st in studies:
        for v in rows:
            if v['study']!=st or int(v['lcp'])==0 or '/repeat/' in v['source']:continue
            path=Path(v['source']).parent
            jobs.append(dict(study=st,origin=path.as_posix(),idx=len(jobs)+1,old_warnings=int(v['lcp']),first=float(v['first']),initial_log=v['sha256']))
    return jobs
def inputs(job):
    base=RES/job['origin']
    m=readj(base/'meta.json')
    isfb='kp' in m
    src=ROOT/m['source'] if isfb else base
    parent=readj(src/'meta.json')if isfb else m
    xml=gzip.decompress((src/'configuration.xml.gz').read_bytes())
    axis=m['mode'] if isfb else m['options'].get('solver','published')
    assert axis in ['published','local'],(base,axis)
    summ=m.get('summary',m)
    step=parent['summary']['step']
    ctrl=b''
    if isfb:
        assert m['contact']=='box' and CODE(xml)==m['source_hash']
        q=[m[u]for u in ('kp','kd','delay','time_constant','limit')]
        # Recreate the original finite byte sequence. Keep all gains and phase clocks.
        trials=[fb.BASE_T*parent['options'].get('clock_factor',1.),parent['summary']['period'],fb.BASE_T]
        for T,trace in itertools.product(dict.fromkeys(trials),[0,1]):
            ctrl=np.r_[T,q,fb.WT,fb.BINS.ravel()].astype('<f8').tobytes()
            if CODE(ctrl+fb.BIN['box',axis].encode()+CODE(xml).encode()+bytes([trace]))==m['hash']:break
        else:raise ValueError(str(base)+' feedback input was not recovered exactly')
    v=dict(xml=xml,ctrl=ctrl,exe=ENG/(axis+'.exe'),target=10. if isfb else summ['target_s'],step=step,leg=parent['summary']['leg_scale'],
           summary=summ,axis=axis,source=src,feedback=isfb)
    return v
def trace(folder,z,names,bones):
    np.savez_compressed(folder/'trace.npz',time=z[:,0],bodies=names,shafts=bones,states=z[:,1:274].reshape(-1,21,13),
       stress=z[:,274:280],grf=z[:,280:290],energy=z[:,290:])
def run(job,dest,v=None,passive=False):
    folder=dest/job['origin'];folder.mkdir(exist_ok=True,parents=True)
    path=folder/'meta.json'
    if v is None:v=inputs(job)
    xml,ctrl,exe,target=v['xml'],v['ctrl'],v['exe'],v['target']
    old=v['summary'];step=v['step'];leg=v['leg']
    use_trace=bool(v.get('force_trace',job['study']in STUDIES[:4] and v['axis']=='local'))
    full=job['idx']%45==1 or passive
    sig=CODE(xml+ctrl+sha(exe).encode()+bytes([use_trace,passive,full])+str(target).encode()+str(job['first']).encode()+v.get('posture',b''))
    if path.is_file() and readj(path)['sig']==sig:return readj(path)
    t=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=W,prefix='boxrev_')as tmp:
        w=Path(tmp);(w/'src.xml').write_bytes(xml)
        if ctrl:(w/'feedback.f64').write_bytes(ctrl)
        if v.get('posture'):(w/'posture.f64').write_bytes(v['posture'])
        if use_trace:(w/'trace.flag').write_text(str(v.get('skip',50)))
        cmd=[exe,'-c','src.xml','--runTimeLimit','2']
        if not v.get('original',False):cmd+=['--simulationTimeLimit',str(target)]
        env={k:x for k,x in os.environ.items()if k not in ['APEX_BOX_FULL','APEX_BOX_PASSIVE']}
        if full:env['APEX_BOX_FULL']='1'
        if passive:env['APEX_BOX_PASSIVE']='1'
        p=subprocess.run(cmd,cwd=w,capture_output=True,env=env,timeout=720)
        log=p.stdout+p.stderr;(folder/'solver.log').write_bytes(log)
        if p.returncode:raise ValueError((job,p.returncode,log[-270:]))
        rec=readtab(w/'box.csv')
        assert len(rec)==log.count(b'LCP internal error'),job
        times=re.findall(rb't=(\S+) ODE warning \d+ LCP internal error',log)
        if job['old_warnings']:
            assert rec and abs(float(times[0])-job['first'])<1.e-8,(job,log[:140])
        else:assert not rec
        for name in ['box.csv','control.csv','posture.csv','wrench_summary.csv']:
            if (w/name).is_file():(folder/name).write_bytes((w/name).read_bytes())
        for name in ['events.bin','systems.bin']:
            if (w/name).is_file() and rec:(folder/(name+'.gz')).write_bytes(gzip.compress((w/name).read_bytes(),compresslevel=2,mtime=0))
        row={a:float(b)for a,b in readtab(w/'summary.csv')[0].items()}
        if passive or not rec:
            for k in ['steps','time_s','travel_m','mechanical_J','metabolic_J']:
                if k in old:assert row[k]==old[k],(job,k)
        route=sum(len(a.read_text().splitlines())for a in w.glob('*_invalid.txt'))
        peak=max(row[f'peak{j}']for j in range(6))
        done=row['time_s']>=target-step*.02 and not row['invalid'] and b'Failed' not in log
        stable=row['min_z']>=2.*leg and row['max_sin_pitch']<.38 and row['min_vx']>0 and row['max_abs_y']<=1.05*leg
        speed=abs(row['mean_mps']/5.56-1.)<=.03
        structural=done and stable and not route and peak<=100.
        if use_trace and (structural and speed or v.get('force_trace')):
            z=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
            layout=(w/'layout.txt').read_text().splitlines()
            names=[x.split()[1]for x in layout if x.startswith('body ')]
            bones=[x.split()[1]for x in layout if x.startswith('shaft ')]
            trace(folder,z,names,bones)
        extra={}
        if (w/'world.f64').is_file():
            aux=np.fromfile(w/'world.f64','<f8').reshape(-1,26)
            assert len(aux)==row['steps']
            extra=dict(head_Ns=aux[:,22].sum()*step,tail_Ns=aux[:,25].sum()*step,hinge_rms_Nm=np.sqrt(np.mean(aux[:,3]**2+aux[:,5]**2)))
    largest=lambda a:max((float(r[a])for r in rec),default=0.)
    assert largest('repaired')<=1.e-12 and largest('after_free')<=1.e-7
    r=dict(**job,axis=v['axis'],ctrl=v['feedback'],repairs=len(rec),first_check=bool(rec),matrix=full,peak_MPa=peak,completed=done,upright=stable,
        matched=speed,route_samples=route,structural=structural,qualified=structural and speed,step=step,target_s=target,
        mechanical_COT=row['mechanical_J']/(row['mass_kg']*max(.01,row['travel_m'])),before=largest('native'),after=largest('repaired'),
        freeerr=largest('after_free'),delta=largest('change_N'),old_peak=old.get('peak_MPa',old.get('peak',-1.)),old_steps=int(old['steps']),
        **row,elapsed_s=time.perf_counter()-t,sig=sig,xml=CODE(xml),command=CODE(ctrl),**extra)
    writej(path,r);return r
def lock(phase,jobs):
    v=dict(jobs=jobs,programs={p.stem:sha(p)for p in sorted(ENG.glob('*.exe'))},policy=sha(ROOT/'docs/方框求解复核.md'),prior=sha(OUT/'prior.csv'))
    path=OUT/(phase+'_protocol.json')
    if path.is_file():assert v==readj(path)
    else:
        writej(path,v);checkpoint('box_review_lock',phase=phase,sha=sha(path),n=len(jobs))
def execute(phase,jobs,threads,worker,chunk=160):
    t=time.perf_counter()
    lock(phase,jobs)
    rows=[]
    with Meter('box_'+phase,1.)as m,ThreadPoolExecutor(threads)as pool:
        for start in range(0,len(jobs),chunk):
            m.stage=jobs[start]['study']
            rows.extend(list(pool.map(worker,jobs[start:start+chunk])))
            table(OUT/(phase+'.csv'),rows,list(dict.fromkeys(k for r in rows for k in r)))
            print(phase,m.stage,len(rows),len(jobs),'seconds',round(time.perf_counter()-t,1),'events',sum(r['repairs']for r in rows),flush=True)
    s=dict(n=len(rows),steps=sum(int(r['steps'])for r in rows),seconds=time.perf_counter()-t,original=sum(r['old_warnings']for r in rows),
        retries=sum(r['repairs']for r in rows),before=max(r['before']for r in rows),after=max(r['after']for r in rows),free=max(r['freeerr']for r in rows))
    writej(OUT/(phase+'_stats.json'),s);checkpoint('box_review',phase=phase,**s);print(s)
def main(args):
    fb.set_reference()
    jobs=index(args.phase);print(args.phase,len(jobs),flush=True)
    if args.validate:
        bad=[]
        with ThreadPoolExecutor(12)as pool:
            def review(j):
                try:inputs(j)
                except Exception as e:bad.append([j['origin'],repr(e)])
            list(pool.map(review,jobs))
        print('unresolved',len(bad),bad[:4]);assert not bad
    else:execute(args.phase,jobs,args.threads,lambda j:run(j,OUT/'replay'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=['main','earlier'],default='main')
    p.add_argument('--threads',type=int,default=25)
    p.add_argument('--validate',action='store_true')
    main(p.parse_args())
