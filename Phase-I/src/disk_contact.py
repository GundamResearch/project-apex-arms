"""Cross-check identical archived XML under regularized disk contact versus the ODE box."""
from challenges import *
from prototypes import CP
from paired_control import CTR
from concept_controls import OUT as CCTR
from concurrent.futures import ThreadPoolExecutor,as_completed
import tempfile,gzip
OUT=RES/'disk_contact'
REPORT=OUT/'reports'
def paths(n,test,m):
    if test.startswith('ctrl'):
        return (CTR if not n.startswith('C') else CCTR)/'long'/f'{n}_{test[4:]}_{m}'
    return (CH if not n.startswith('C') else CP)/'ode'/f'{n}_{test}_{m}'
def force_summary(grf,mu):
    z=grf.reshape(-1,5)
    k=z[:,2]>.05*M0*g
    f=z[k,2]
    if len(f)==0:return dict(n_foot=0,fmax=0.,f95=0.,excess=0.,excess_load=0.)
    p=np.linalg.norm(z[k,:2],axis=1)/f
    return dict(n_foot=len(f),fmax=p.max(),f95=np.percentile(p,95),excess=np.mean(p>mu+1.e-4),excess_load=f@(p>mu+1.e-4)/f.sum())
def stored(t):
    return REPORT/t['tag']
def run_one(t):
    n,test,m,eps=t['animal'],t['test'],t['mode'],t['eps']
    original=paths(n,test,m)
    input_0=original/'configuration.xml.gz'
    src=gzip.decompress(input_0.read_bytes())
    input_h=hashlib.sha256(src).hexdigest()
    runner=ROOT/'third_party'/f'cone_{m}.exe'
    target=stored(t);target.mkdir(parents=True,exist_ok=True)
    if (target/'meta.json').exists():
        old=readj(target/'meta.json')
        if old['source_hash']==input_h and old.get('solver_hash')==BIN[m] and old['eps']==eps:return old
    r0=readj(original/'meta.json')['summary']
    collect=test=='nominal' and eps=='1e-11'
    sample=collect and n=='Stan' and m=='local'
    st=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=W,prefix='disk_') as d:
        w=Path(d)
        (w/'src.xml').write_bytes(src)
        (w/'trace.flag').write_text('50')
        env=dict(os.environ,APEX_CONE_EPS=eps)
        env.pop('APEX_CONE_SAMPLE',None)
        if sample:env['APEX_CONE_SAMPLE']='1'
        pr=subprocess.run([runner,'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=w,env=env,capture_output=True,timeout=240)
        (target/'solver.log').write_bytes(pr.stdout+pr.stderr)
        if pr.returncode or not (w/'disk.csv').exists() or not (w/'summary.csv').exists():raise RuntimeError((t,pr.stderr[:400]))
        disk={k:float(v) for k,v in readtab(w/'disk.csv')[0].items()}
        r={k:float(v) for k,v in readtab(w/'summary.csv')[0].items()}
        if sample:
            mats={}
            for p in sorted(w.glob('contact_*.bin')):mats[p.stem]=np.fromfile(p,'u1')
            np.savez_compressed(OUT/'system_samples.npz',**mats)
        route=[name for p in w.glob('*_invalid.txt') for name in p.read_text().splitlines()]
        z=np.fromfile(w/'motion.f64',dtype='<f8').reshape(-1,292)
        if collect:
            layout=(w/'layout.txt').read_text().splitlines()
            names=[v.split()[1] for v in layout if v.startswith('body')];shafts=[v.split()[1] for v in layout if v.startswith('shaft')]
            np.savez_compressed(target/'trace.npz',time=z[:,0],bodies=names,shafts=shafts,states=z[:,1:274].reshape(-1,21,13),
                       stress=z[:,274:280],grf=z[:,280:290],energy=z[:,290:])
        mu=TESTS.get(test,{}).get('traction',1.)
        fs=force_summary(z[:,280:290],mu)
    r['peak_MPa']=max(r[f'peak{i}'] for i in range(6))
    r['completed']=bool(r['time_s']>=10.-2.e-6 and not r['invalid'] and b'Failed' not in pr.stderr+pr.stdout)
    r['upright']=bool(r['min_z']>=2 and r['max_sin_pitch']<.38 and r['min_vx']>0 and r['max_abs_y']<1.05)
    r['route_samples']=len(route)
    r['route_fail']='|'.join(sorted(set(route)))
    r['threshold_pass']=r['peak_MPa']<=100.
    r['converged']=disk['nonconv']==0
    r['pass']=bool(r['completed'] and r['upright'] and not route and r['threshold_pass'] and r['converged'])
    r['mechanical_COT']=r['mechanical_J']/(r['mass_kg']*max(.001,r['travel_m']))
    r['reason']='nonconverged' if not r['converged'] else 'dynamic_geometry' if route else 'overload' if not r['threshold_pass'] else 'stopped' if not r['completed'] else 'posture' if not r['upright'] else 'pass'
    r['target_s']=10.;r['period']=r0['period']
    a=dict(**t,source=original.relative_to(ROOT).as_posix(),source_hash=input_h,solver_hash=BIN[m],wall_s=time.perf_counter()-st,
          box_pass=r0['pass'],box_time=r0['time_s'],box_peak=r0['peak_MPa'],box_complete=r0['completed'],box_speed=r0['mean_mps'],box_upright=r0['upright'],
          **r,**disk,**fs)
    writej(target/'meta.json',a)
    return a
NAMES=['Stan','F20','A20','C1','C2','C3']
BIN={m:sha(ROOT/'third_party'/f'cone_{m}.exe') for m in MODES}
def plan():
    selection=readj(CTR/'selection.json')
    lst=[]
    for eps in ['1e-11','1e-9','1e-12']:
        tests=list(TESTS)+['ctrl%03d'%i for i in selection['union']] if eps=='1e-11' else ['nominal']
        for test in tests:
            for n in NAMES:
                for m in MODES:
                    lst.append(dict(animal=n,mode=m,test=test,eps=eps,tag=f'{n}_{test}_{eps}_{m}',
                                    neutral=test.startswith('ctrl') and int(test[4:]) in selection['neutral']))
    return lst
def paired(rows):
    pairs=[]
    for p,l in zip(rows[::2],rows[1::2]):
        assert p['tag'].replace('published','local')==l['tag'] and p['source_hash']==l['source_hash']
        ok=p['completed'] and l['completed']
        matched=p['steps']==l['steps'] and abs(p['travel_m']-l['travel_m'])<1.e-8
        if ok:assert matched
        controller=p['test'].startswith('ctrl')
        speed=not controller or abs(l['mean_mps']/5.56-1)<=.03
        bspeed=not controller or abs(l['box_speed']/5.56-1)<=.03
        pairs.append(dict(animal=p['animal'],test=p['test'],eps=p['eps'],neutral=p['neutral'],arm='control' if controller else 'challenge' if p['eps']=='1e-11' else 'tolerance',
               complete=ok,matched=matched,upright=p['upright'] and l['upright'],converged=p['converged'] and l['converged'],
               pass_both=p['pass'] and l['pass'] and speed,pass_box=p['box_pass'] and l['box_pass'] and bspeed,
               box_complete=p['box_complete'] and l['box_complete'],box_peak=max(p['box_peak'],l['box_peak']),
               published=p['peak_MPa'],local=l['peak_MPa'],peak=max(p['peak_MPa'],l['peak_MPa']),end_s=min(p['time_s'],l['time_s']),
               speed=l['mean_mps'],mechanical_COT=l['mechanical_COT'],fmax=l['fmax'],mu_excess_load=l['excess_load'],
               max_rel=max(p['relative_residual'],l['relative_residual']),nonconv=max(p['nonconv'],l['nonconv'])))
    return pairs
def report(items):
    pairs=paired(items)
    table(OUT/'paired.csv',pairs)
    summary=[]
    for n in NAMES:
        for arm in ['challenge','control','neutral']:
            rows=[r for r in pairs if r['animal']==n and (r['arm']==arm or arm=='neutral' and r['neutral'])]
            summary.append(dict(animal=n,arm=arm,n_pairs=len(rows),box_complete=sum(r['box_complete'] for r in rows),box_pass=sum(r['pass_box'] for r in rows),
                      disk_complete=sum(r['complete'] for r in rows),disk_pass=sum(r['pass_both'] for r in rows),disk_nonconv=sum(not r['converged'] for r in rows),
                      pass_intersection=sum(r['pass_box'] and r['pass_both'] for r in rows)))
    table(OUT/'summary.csv',summary)
    base=[]
    for r in items:
        if r['test']!='nominal' or r['mode']!='local' or r['eps']!='1e-11':continue
        for protocol,path in [('ODE',ROOT/r['source']),('disk',stored(r))]:
            z=np.load(path/'trace.npz')
            base.append(dict(animal=r['animal'],formulation=protocol,**force_summary(z['grf'],1.)))
    table(OUT/'friction.csv',base)
    for r in summary:print(r['animal'],r['arm'],r['box_pass'],r['disk_pass'],r['disk_nonconv'],flush=True)
def main():
    start=time.perf_counter()
    OUT.mkdir(exist_ok=True)
    todo=plan()
    table(OUT/'plan.csv',todo)
    assert all((paths(r['animal'],r['test'],r['mode'])/'configuration.xml.gz').exists() for r in todo)
    with Meter('disk_contact',.5) as mon:
        results={}
        for arm in ['nominal','challenge','control','tolerance']:
            group=[r for r in todo if ('tolerance' if r['eps']!='1e-11' else 'control' if r['test'].startswith('ctrl') else 'nominal' if r['test']=='nominal' else 'challenge')==arm]
            mon.stage=arm
            with ThreadPoolExecutor(16) as pool:
                fs={pool.submit(run_one,j):j['tag'] for j in group}
                for f in as_completed(fs):
                    v=f.result()
                    results[v['tag']]=v
                    if len(results)%16==0 or all(r['tag'] in results for r in group):
                        done=[results[r['tag']] for r in todo if r['tag'] in results]
                        table(OUT/'runs.csv',done)
                        print(arm,len(results),'passes',sum(r['pass'] for r in done),'inexact',sum(not r['converged'] for r in done),'steps',int(sum(r['steps'] for r in done)),flush=True)
            checkpoint('disk_'+arm,n=len(group),seconds_cumulative=time.perf_counter()-start)
    rows=[results[r['tag']] for r in todo]
    report(rows)
    stats=dict(n=len(rows),steps=int(sum(r['steps'] for r in rows)),contact_steps=int(sum(r['contact_steps'] for r in rows)),newton_iterations=int(sum(r['newton'] for r in rows)),
           nonconv_steps=int(sum(r['nonconv'] for r in rows)),failed_runs=sum(not r['converged'] for r in rows),max_violation_N=max(r['max_cone_violation_N'] for r in rows),
           seconds=time.perf_counter()-start)
    writej(OUT/'summary.json',stats);print(stats);checkpoint('disk_all',**stats)
if __name__=='__main__':main()