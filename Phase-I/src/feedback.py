"""Delayed tracking. One common template, bounded activation increments, no external forces.
Test whether inferred structural gains depend on the brittle open-loop motion primitive.
"""
from robust_trials import solutions,TR
from challenges import *
from monitor import Meter
from ode import gzip,tempfile
from concurrent.futures import as_completed,ThreadPoolExecutor
import functools,hashlib
FB=RES/'feedback'
DATA=FB/'reference.npz'
BASE_T=1.05972657067207376
CHARTS=['Stan','F20','A20','C1','C2','C3','NR20','NU20','NR30','NU30','BR20','BU20','BR30','BU30']
EXE={(c,m):ROOT/'third_party'/('feedback_'+c+'_'+m+'.exe') for c in ('box','disk') for m in MODES}
BIN={k:sha(p) for k,p in EXE.items()}
def source(n,m):
    if n.startswith(('NR','BR','NU','BU')):return TR/'ode'/f'{n}_nominal_box_{m}'
    return RES/('concepts' if n.startswith('C') else 'challenges')/'ode'/f'{n}_nominal_{m}'
def prepare():
    FB.mkdir(exist_ok=True)
    p=source('Stan','published')
    xml=gzip.decompress((p/'configuration.xml.gz').read_bytes())
    with tempfile.TemporaryDirectory(dir=W,prefix='feedback_target_') as td:
        target=Path(td)
        (target/'src.xml').write_bytes(xml)
        (target/'measure_lengths.flag').touch()
        (target/'trace.flag').write_text('50')
        cmd=[EXE['box','published'],'-c','src.xml','--simulationTimeLimit',str(2*BASE_T),'--runTimeLimit','2']
        trial=subprocess.run(cmd,cwd=target,timeout=120,capture_output=True,check=True)
        record=np.fromfile(target/'lengths_history.f64',dtype='<f8').reshape(-1,79)
        names=(target/'names.txt').read_text().splitlines()
        obs=np.fromfile(target/'motion.f64',dtype='<f8').reshape(-1,292)
        original=np.load(p/'trace.npz')
        matched=np.array_equal(original['states'][:len(obs)],obs[:,1:274].reshape(-1,21,13))
        t=record[:,0];z=record[:,1:]
        print('target',z.shape,'names',len(names),'initial',z[0].min(),'min',z.min(),'max',z.max(),'exact',matched,flush=True)
        assert matched and z.min()>.02 and len(names)==78
        np.savez_compressed(FB/'training_lengths.npz',time=t,paths=z,names=names)
        from scipy.interpolate import interp1d
        period=512;phase=np.arange(period)/period
        interp=interp1d(t,z/z[0],axis=0)
        vals=interp(phase*BASE_T)
        vals2=interp((1+phase)*BASE_T)
        y=(vals+vals2)/2
        close=(interp(BASE_T*2-.0001)+interp(BASE_T))*.5
        # Continuous periodic de-trending; target exactly one at phase origin.
        y-=np.outer(phase,close-y[0])
        y+=1.-y[0]
        assert abs(y[0]-1.).max()<1e-10
        weights=np.array([k[5:] in A0 if k.startswith('Right') else k[4:] in A0 for k in names],float)
        print('active feedback',weights.sum(),flush=True)
        assert weights.sum()==58
        np.savez_compressed(DATA,bins=y,names=names,weights=weights,range=np.ptp(y,axis=0))
        table(FB/'muscles.csv',[dict(index=i,id=k,measured_length0_m=z[0,i],enabled=int(weights[i]),
            min_relative=y[:,i].min(),max_relative=y[:,i].max(),second_cycle_rms=np.sqrt(np.mean((vals[:,i]-vals2[:,i])**2))) for i,k in enumerate(names)])
        checkpoint('feedback_reference',n_path=78,active=58,exact=matched,steps=len(z))
    return y,weights
GRID=[(0.,0.)]+[(p,d) for p in [.125,.5,1.,2.,4.] for d in [0.,.01,.04,.10]]
@functools.lru_cache(None)
def inputs(n,m):
    p=source(n,m)
    xml=gzip.decompress((p/'configuration.xml.gz').read_bytes())
    return xml,hashlib.sha256(xml).hexdigest()
def run_case(config):
    n,test,fric,m,kp,kd,delay,tc,limit,save,trace,*extra=config
    origin,period=extra if extra else (source(n,m),BASE_T)
    tag=f'{n}_{test}_{fric}_{m}'
    path=save/tag
    path.mkdir(exist_ok=True,parents=True)
    if extra:
        xml=gzip.decompress((origin/'configuration.xml.gz').read_bytes())
        s0=hashlib.sha256(xml).hexdigest()
    else:xml,s0=inputs(n,m)
    ctrl=np.r_[period,kp,kd,delay,tc,limit,WT,BINS.ravel()].astype('<f8').tobytes()
    identity=hashlib.sha256(ctrl+BIN[fric,m].encode()+s0.encode()+bytes([int(trace)])).hexdigest()
    out=path/'meta.json'
    if out.exists():
        meta=readj(out)
        if meta.get('hash')==identity:return meta
    t=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=W,prefix='feedback_') as d:
        w=Path(d)
        (w/'src.xml').write_bytes(xml);(w/'feedback.f64').write_bytes(ctrl)
        if trace:(w/'trace.flag').write_text('50')
        cmd=[EXE[fric,m],'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2']
        env=dict(os.environ,APEX_CONE_EPS='1e-11')
        pr=subprocess.run(cmd,cwd=w,timeout=250,env=env,capture_output=True)
        (path/'solver.log').write_bytes(pr.stdout+pr.stderr)
        if pr.returncode!=0 or not (w/'control.csv').exists():raise ValueError(tag+' '+pr.stderr.decode(errors='ignore')[:250])
        stats={k:float(v) for k,v in readtab(w/'control.csv')[0].items()}
        summary={k:float(v) for k,v in readtab(w/'summary.csv')[0].items()}
        nerr=0;residual=0.
        if fric=='disk':
            disk=readtab(w/'disk.csv')[0]
            nerr=int(disk['nonconv']);residual=float(disk['relative_residual'])
        if trace:
            frames=np.fromfile(w/'motion.f64',dtype='<f8').reshape(-1,292)
            layout=(w/'layout.txt').read_text().splitlines()
            labels=[z.split()[1] for z in layout if z.startswith('body ')]
            shafts=[z.split()[1] for z in layout if z.startswith('shaft ')]
            np.savez_compressed(path/'trace.npz',time=frames[:,0],bodies=labels,shafts=shafts,
                        states=frames[:,1:274].reshape(-1,21,13),stress=frames[:,274:280],grf=frames[:,280:290],energy=frames[:,290:])
        route=[name for p in w.glob('*_invalid.txt') for name in p.read_text().splitlines()]
    v=summary
    done=v['time_s']>=10-2.e-6 and not v['invalid'] and b'Failed' not in pr.stderr+pr.stdout
    stable=v['min_z']>=2 and v['max_sin_pitch']<.38 and v['min_vx']>0 and v['max_abs_y']<=1.05
    peak=max(v[f'peak{i}'] for i in range(6))
    same=abs(v['mean_mps']/5.56-1.)<=.03
    ok=done and stable and not route and not nerr
    assert stats['max_abs_delta']<=limit+1e-10
    summary.update(completed=done,upright=stable,peak_MPa=peak,matched_speed=same,route_samples=len(route),nonconv=nerr,relative_residual=residual,
           structural=ok and peak<=100.,cost=v['mechanical_J']/(v['mass_kg']*max(.01,v['travel_m'])),qualified=ok and peak<=100. and same)
    row=dict(tag=tag,animal=n,contact=fric,test=test,mode=m,kp=kp,kd=kd,delay=delay,time_constant=tc,limit=limit,
         source=origin.relative_to(ROOT).as_posix(),source_hash=s0,hash=identity,wall_s=time.perf_counter()-t,**stats,**summary)
    if kp==0. and kd==0.:
        if n in CHARTS[6:]:
            base=readj(TR/'ode'/f'{n}_nominal_{fric}_{m}'/'meta.json')['summary']
        elif fric=='disk':
            base=readj(RES/'disk_contact'/'reports'/f'{n}_nominal_1e-11_{m}'/'meta.json')
        else:base=readj(source(n,m)/'meta.json')['summary']
        assert stats['max_abs_delta']==0
        for k in ['steps','peak_MPa','travel_m','mechanical_J']:
            if abs(base[k]-row[k])>1e-8:raise AssertionError(f'{tag} {k}: {base[k]} {row[k]}')
    writej(out,row);return row
def combine(raw):
    pairs=[]
    for i in range(0,len(raw),4):
        p,l,d,e=raw[i:i+4]
        assert e['tag']==p['tag'].replace('box_published','disk_local')
        assert len({z['source_hash'] for z in [p,l,d,e]})==1
        for x,y in [(p,l),(d,e)]:
            if x['completed'] and y['completed']:assert abs(x['travel_m']-y['travel_m'])<1.e-8
        pairs.append(dict(animal=p['animal'],test=p['test'],kp=p['kp'],kd=p['kd'],delay=p['delay'],tau=p['time_constant'],limit=p['limit'],
               pass_box=p['qualified'] and l['qualified'],pass_disk=d['qualified'] and e['qualified'],pass_both=all(u['qualified'] for u in (p,l,d,e)),
               box_t=min(p['time_s'],l['time_s']),disk_t=min(d['time_s'],e['time_s']),
               box_done=all(u['completed'] and u['upright'] and not u['route_samples'] for u in (p,l)),
               disk_done=all(u['completed'] and u['upright'] and not u['route_samples'] for u in (d,e)),
               box_max=max(p['peak_MPa'],l['peak_MPa']),disk_max=max(d['peak_MPa'],e['peak_MPa']),nonconv=d['nonconv']+e['nonconv'],
               peak=max(u['peak_MPa'] for u in [p,l,d,e]),box_speed=l['mean_mps'],disk_speed=e['mean_mps'],box_cost=l['cost'],disk_cost=e['cost'],
               rms_delta_box=l['rms_delta'],rms_delta_disk=e['rms_delta'],saturated=max(l['cap_fraction'],e['cap_fraction'])))
    return pairs
def set_reference():
    global BINS,WT
    if not DATA.exists():prepare()
    q=np.load(DATA);BINS,WT=q['bins'],q['weights']
def execute(configs,path,threads=16):
    results={}
    with ThreadPoolExecutor(threads) as pool:
        futures={pool.submit(run_case,r):i for i,r in enumerate(configs)}
        for f in as_completed(futures):
            row=f.result()
            results[futures[f]]=row
            if len(results)%28==0 or len(results)==len(configs):
                rows=[results[k] for k in sorted(results)]
                table(path,rows)
                print(path.stem,len(rows),'/',len(configs),'qual',sum(v['qualified'] for v in rows),'nonconv',sum(v['nonconv'] for v in rows),flush=True)
    return rows
def main():
    t0=time.perf_counter()
    set_reference()
    config=[(n,f'G{i:02d}',fric,m,kp,kd,.050,.024,.10,FB/'runs',False) for i,(kp,kd) in enumerate(GRID) for n in CHARTS for fric in ('box','disk') for m in MODES]
    writej(FB/'protocol.json',dict(n=len(config),charts=CHARTS,grid=GRID,delay_s=.05,time_constant_s=.024,bound=.1,
        template=sha(DATA),gain_units=['relative','seconds'],update_s=.002,firmware={c+'_'+m:s for (c,m),s in BIN.items()}))
    with Meter('reflex',.50) as mon:
        mon.stage='zero'
        rows=execute(config[:56],FB/'zero.csv')
        checkpoint('feedback_zero',steps=int(sum(r['steps'] for r in rows)),n=len(rows),exact=True)
        mon.stage='gain_grid'
        rows+=execute(config[56:],FB/'active.csv')
    table(FB/'runs.csv',rows)
    pairs=combine(rows)
    table(FB/'pairs.csv',pairs)
    groups=[]
    for n in CHARTS:
        z=[r for r in pairs if r['animal']==n and r['test']!='G00']
        valid=[r for r in z if r['box_done'] and r['disk_done'] and not r['nonconv']]
        best=min(valid,key=lambda u:u['peak']) if valid else None
        groups.append(dict(animal=n,n=len(z),pass_box=sum(r['pass_box'] for r in z),pass_disk=sum(r['pass_disk'] for r in z),
              pass_both=sum(r['pass_both'] for r in z),complete_both=len(valid),nonconv=sum(bool(r['nonconv']) for r in z),
              min_peak=best['peak'] if best else '',test=best['test'] if best else ''))
    table(FB/'summary.csv',groups)
    state=dict(n=len(rows),steps=int(sum(r['steps'] for r in rows)),n_check=56,n_gains=len(GRID)-1,sets=len(pairs),
         nonconv=sum(bool(r['nonconv']) for r in rows),passed_both=sum(r['pass_both'] for r in pairs),seconds=time.perf_counter()-t0)
    writej(FB/'summary.json',state);print(state);checkpoint('feedback',**state)
if __name__=='__main__':main()