"""High frequency signed and unsigned actuator bookkeeping. No extra force or control input."""
from common import *
import multirate as dt
import feedback as fb
import gzip, tempfile, subprocess, os, itertools
from monitor import Meter
from concurrent.futures import ThreadPoolExecutor
from argparse import ArgumentParser
P=RES/'power';US=100
def work(trial):
    k,c,g=trial
    label='_'.join(trial);folder=P/'runs'/label
    folder.mkdir(parents=True,exist_ok=True)
    exe=ROOT/'third_party'/f'power_{g}.exe'
    config,previous=dt.sources(k,c,g,'local')
    blob=fb.BASE_T
    signal=np.r_[blob,4.,.04,.05,.024,.10,fb.WT,fb.BINS.ravel()].astype('<f8').tobytes() if c=='G19' else b''
    xml=gzip.decompress((config/'configuration.xml.gz').read_bytes())
    ref=previous/'trace.npz'
    src=readj(previous/'meta.json');s=src.get('summary',src)
    base=readj(RES/'multirate/runs'/f'{label}_local_100/meta.json')
    sig=hashlib.sha256(xml+signal+sha(exe).encode()+sha(ref).encode()+sha(__file__).encode()).hexdigest()
    done=folder/'report.json'
    if done.exists() and readj(done)['sig']==sig:return readj(done)
    t=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=W,prefix='power_') as d:
        w=Path(d);(w/'src.xml').write_bytes(xml);(w/'trace.flag').write_text('50')
        if signal:(w/'feedback.f64').write_bytes(signal)
        pr=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=w,capture_output=True,check=True,
            env=dict(os.environ,APEX_CONE_EPS='1e-11'),timeout=600)
        (folder/'solver.log').write_bytes(pr.stdout+pr.stderr)
        out={a:float(b) for a,b in readtab(w/'summary.csv')[0].items()}
        for name in ['mechanical_J','metabolic_J','steps','travel_m','time_s']:
            assert out[name]==float(base[name]),(label,name,out[name],base[name])
        assert abs(s['peak_MPa']-max(out[f'peak{i}'] for i in range(6)))<1e-7
        motors=readtab(w/'muscle_work.csv');keys=list(motors[0])[1:]
        agg=np.array([[float(m[j]) for j in keys] for m in motors])
        assert agg.shape==(78,14) and np.isfinite(agg).all()
        raw=np.fromfile(w/'powers.f64','<f8').reshape(-1,15)
        z=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
        nm=[ln.split()[1] for ln in (w/'layout.txt').read_text().splitlines() if ln.startswith('body ')]
        st=z[:,1:274].reshape(-1,21,13)
        with np.load(ref) as a:
            assert np.array_equal(a['states'],st) and np.array_equal(a['energy'],z[:,-2:])
        x=st[:,nm.index('Trunk'),0]
        assert np.array_equal(raw[:,0],z[:,0]) and np.array_equal(raw[:,[1,4]],z[:,-2:])
        np.savez_compressed(folder/'history.npz',history=raw,x=x,names=['time_s']+keys)
        table(folder/'actuators.csv',motors)
    balances=[abs(agg[:,0].sum()-out['mechanical_J']),abs(agg[:,3].sum()-out['metabolic_J']),abs(agg[:,1].sum()+agg[:,2].sum()-out['mechanical_J']),
              np.max(abs(agg[:,1]-agg[:,2]-agg[:,12]))]
    assert max(balances)<.001
    # The integration covers 100001 ticks on completed trials (10.0001 s); interior windows use 
    # exact 5 ms sample differences and never include results after a failed solve.
    costs=[]
    for tag,lo,hi in [('full',None,None),('early',0,400),('interior',200,1800)]:
        if tag=='full':
            if not (base['complete'] and base['upright'] and base['matched'] and not base['route'] and not base['nonconv']):continue
            dist=out['travel_m'];e=agg.sum(0);duration=out['time_s']
        else:
            if len(x)<=hi:continue
            dist=x[hi]-x[lo];e=raw[hi,1:]-raw[lo,1:];duration=raw[hi,0]-raw[lo,0]
        assert dist>0
        norm=dist*out['mass_kg']
        costs.append(dict(key=k,control=c,contact=g,window=tag,seconds=duration,m=dist,mass=out['mass_kg'],v=dist/duration,
            net=e[0]/norm,positive=e[1]/norm,negative=e[2]/norm,gross=e[12]/norm,metabolic=e[3]/norm,
            contractile_positive=e[4]/norm,contractile_negative=e[5]/norm,component_gap=(e[4:10].sum()-e[0])/norm,
            component_abs_error=e[10]/e[12],mean_activation=e[11]/(duration*78),rms_activation=np.sqrt(e[13]/(duration*78))))
    res=dict(key=k,control=c,contact=g,label=label,sig=sig,steps=int(out['steps']),samples=len(raw),time_s=out['time_s'],seconds=time.perf_counter()-t,
         nonconv=base['nonconv'],actuators=len(agg),summary=out,balanced_J=max(balances),windows=costs,ref=previous.relative_to(ROOT).as_posix())
    writej(done,res)
    print(label,len(raw),max(balances),[q['window'] for q in costs],flush=True)
    return res
def main(n):
    keys=readj(RES/'multirate/protocol.json')['specimens']
    t=time.perf_counter();fb.set_reference()
    plans=list(itertools.product(keys,['S4','G19'],['box','disk']))
    protocol=dict(schedule=plans,binary={q.name:sha(q) for q in sorted((ROOT/'third_party').glob('power_*.exe'))},
        implementation=sha(ROOT/'src/power_probe.h'),measurements='signed and absolute MTU work before summing across actuators. 100us P00, local')
    assert len(protocol['binary'])==2
    writej(P/'protocol.json',protocol)
    checkpoint('power_start',sha=sha(P/'protocol.json'))
    with Meter('power',1.) as mon,ThreadPoolExecutor(n) as pool:
        mon.stage='actuator-audit'
        data=list(pool.map(work,plans))
    w=[v for r in data for v in r['windows']];table(P/'windows.csv',w)
    index={(r['key'],r['control'],r['contact'],r['window']):r for r in w}
    assert len(w)==len(index)
    matched=[]
    for k,c,m in itertools.product(keys,['S4','G19'],['full','early','interior']):
        if not all((q,c,g,m) in index for q in (k,'Stan-H0') for g in ('box','disk')):continue
        out=dict(key=k,control=c,window=m)
        for metric in ['v','net','positive','gross','metabolic','contractile_positive','rms_activation']:
            for g in ['box','disk']:
                out[g+'_'+metric]=index[k,c,g,m][metric]/index['Stan-H0',c,g,m][metric]-1.
        matched.append(out)
    table(P/'paired.csv',matched)
    result=dict(n=len(data),steps=sum(r['steps'] for r in data),frames=sum(r['samples'] for r in data),
        actuator_ticks=78*sum(r['steps'] for r in data),balance_max_J=max(r['balanced_J'] for r in data),
        nonconv=sum(v['nonconv'] for v in data),complete_matched=sum(q['window']=='full' for q in matched),
        duration=time.perf_counter()-t,max_abs_gap=max(v['component_abs_error'] for v in w if v['window']=='full'))
    writej(P/'summary.json',result);checkpoint('power',**result);print(result)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--threads',type=int,default=4);main(p.parse_args().threads)
