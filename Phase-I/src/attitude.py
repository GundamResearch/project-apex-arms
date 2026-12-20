"""Unassisted orientation control. See docs/姿态反馈.md for the frozen prescription."""
from launch import ANIMALS,LAW,prescribe,initial,digest,fb
from common import *
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from monitor import Meter
import itertools,xml.etree.ElementTree as ET,functools,gzip,tempfile,subprocess,argparse
OUT=RES/'attitude'
STUDIES=['original','balanced'];SEEDS=[841301,841302]
def plan():
    src=RES/'factorial/ode/Stan-H0_P00_box_local'
    f=src/'trace.npz'
    with np.load(f) as z:
        tm=z['time'];tr=z['states'][:,list(z['bodies']).index('Trunk')]
    P=fb.BASE_T
    phase=(np.arange(512)+.5)/512
    R=Rotation.from_quat(tr[:,3:7],scalar_first=True).as_matrix()
    template=np.array([np.interp(P*(np.arange(1,8)[:,None]+phase),tm,v).mean(0) for v in [-R[:,2,0],tr[:,11],tr[:,2],tr[:,9]]]).T
    xml=ET.fromstring(gzip.decompress((src/'configuration.xml.gz').read_bytes()))
    drivers={e.get('TargetID'):e for e in xml.findall('DRIVER')}
    z=np.load(fb.DATA);order=z['names'];weight=z['weights']
    assert len(order)==78 and np.array_equal(sorted(drivers),order) and weight.sum()==58
    def base(shift):
        cols=[]
        for n in order:
            a=drivers[n];pulse=np.zeros(512)
            assert a.get('Type')=='StackedBoxCar'
            for T,d,w,h in zip(*(nvec(a.get(k)) for k in ['CycleTimes','Delays','Widths','Heights'])):
                assert abs(T-P)<1.e-10
                x=(phase+shift-(d%1.))%1.
                pulse+=h*((x>0)&(x<(w%1.)))
            cols.append(np.clip(pulse,0,1))
        return np.array(cols).T
    drive=base(0.);slope=base(.04)-base(-.04)
    sign=np.array([1 if n.startswith('Left') else -1 for n in order])*weight
    blob=b''.join(np.asarray(v,dtype='<f8').tobytes() for v in [P,sign,template,drive,slope])
    seed=readj(RES/'launch/selection.json')
    centers=np.array([seed['vectors'][str(seed['choices'][k][0])] for k in ANIMALS])
    setting=dict(helpers={f:sha(ROOT/'src'/f) for f in ('launch.py','attitude.py','attitude.h','retry.h')},targets=ANIMALS,studies=STUDIES,
        seeds=SEEDS,bin={s+'_'+c:sha(ROOT/'third_party'/f'attitude_{s}_{c}.exe') for s,c in itertools.product(STUDIES,LAW)},
        note=sha(ROOT/'docs/姿态反馈.md'),cycle=sha(f),launch=sha(RES/'launch/selection.json'),reference=sha(fb.DATA),controller=digest(blob),centers=centers.tolist(),
        activation=.15,latency=.05,sampling=.002,tc=.024,first=128,iterations=16,batch=24,train_trials=2048,elite=8,max_time=3.,test_time=10.)
    path=OUT/'protocol.json'
    if path.exists():assert readj(path)==setting
    else:
        writej(path,setting)
        np.savez_compressed(OUT/'targets.npz',names=order,sign=sign,template=template,drive=drive,slope=slope,period=P)
        (OUT/'input.f64').write_bytes(blob)
        checkpoint('attitude_lock',sha=sha(path),n=2048)
    assert (OUT/'input.f64').read_bytes()==blob
    return blob,centers
def task(args):
    raw,stage,num,k,s,g,arm,on,X=args
    id=f'B{num:03}_{k}_{s}_{g}_{arm}_'+('on' if on else 'off')
    p=OUT/stage/id;p.mkdir(exist_ok=True,parents=True)
    tm=time.perf_counter()
    xml,disp=prescribe(k,arm,X[:3])
    cmd=raw+np.asarray(X[3:] if on else np.zeros(8),dtype='<f8').tobytes()
    exe=ROOT/'third_party'/f'attitude_{s}_{g}.exe'
    target=3. if stage=='train' else 10.
    token=digest(xml+cmd+sha(exe).encode()+str(target).encode())
    path=p/'audit.json'
    if path.exists() and (v:=readj(path))['token']==token:return v
    with tempfile.TemporaryDirectory(dir=W,prefix='apx_posture_') as td:
        w=Path(td)
        (w/'src.xml').write_bytes(xml);(w/'trace.flag').write_text('50')
        (w/'posture.f64').write_bytes(cmd)
        proc=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit',str(target),'--runTimeLimit','2'],cwd=w,check=True,
                env=dict(os.environ,APEX_CONE_EPS='1e-11',APEX_RETRY_ON='1'),timeout=500,capture_output=True)
        lg=proc.stdout+proc.stderr;(p/'solver.log').write_bytes(lg)
        result={q:float(u) for q,u in readtab(w/'summary.csv')[0].items()}
        diag={q:float(u) for q,u in readtab(w/'posture.csv')[0].items()}
        disk=readtab(w/'disk.csv')[0] if g=='disk' else {}
        retry=int(disk.get('samples',0));nc=int(disk.get('nonconv',0))
        if retry:
            for x in list(w.glob('contact_*.bin'))+[w/'exception.dat',w/'disk.csv']:(p/x.name).write_bytes(x.read_bytes())
        z=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
        names=[i.split()[1] for i in (w/'layout.txt').read_text().splitlines() if i.startswith('body ')]
        data=z[:,1:274].reshape(-1,21,13)
        observed=np.fromfile(w/'sensors.f64','<f8').reshape(-1,13)
        assert diag['updates']==len(observed) and 58*diag['steps']==diag['commands'] and diag['max_delta']<.15000001
        assert diag['steps']==result['steps'] and (observed[:25,5:]==0.).all()
        invalid=sum(len(f.read_text().splitlines()) for f in w.glob('*_invalid.txt'))
        t=z[:,0];tr=data[:,names.index('Trunk')]
        if s=='balanced':assert float(readtab(w/'wrench_summary.csv')[0]['error_Nm'])<1.e-5
        if stage=='zero':
            prev=RES/('world' if s=='original' else 'couple')/'free'/f'{k}_S4_{g}'
            with np.load(prev/'trace.npz') as baseline:
                assert np.array_equal(baseline['states'],data) and np.array_equal(baseline['energy'],z[:,-2:]) and np.array_equal(baseline['stress'],z[:,274:280])
            assert diag['max_delta']==0.
        elif stage=='check' and on and arm=='P' and s=='original':
            path0=OUT/'train'/id
            with np.load(path0/'samples.npz') as trn:
                m=len(trn['time']);assert np.array_equal(t[:m],trn['time']) and np.array_equal(tr[:m],trn['trunk'])
    R=Rotation.from_quat(tr[:,3:7],scalar_first=True).as_matrix()
    y=R@initial(k,arm)[6][0][1]
    angle=np.degrees(np.arctan2(np.hypot(y[:,0],y[:,2]),y[:,1]))
    bad=(angle>20)|(abs(tr[:,1])>1.05)|(tr[:,2]<2)|(tr[:,7]<=0)|(abs(R[:,2,0])>=.38)
    elapsed=result['time_s']
    post=t[bad][0] if bad.any() else elapsed
    v=result['travel_m']/elapsed
    matched=abs(v/5.56-1.)<=.03
    done=elapsed>=target-.000001 and not result['invalid'] and b'Failed' not in lg
    stable=not bad.any() and result['min_z']>=2 and result['max_abs_y']<=1.05 and result['min_vx']>0 and result['max_sin_pitch']<.38
    success=bool(stable and done and matched and not invalid and not nc)
    peak=max(result['peak%d'%j]for j in range(6))
    score=post+.20*elapsed-.25*angle.mean()/20.-.2*abs(tr[:,1]).mean()-.20*abs(v/5.56-1.)-.10*diag['rms']-int(bool(invalid or nc))
    if stage=='train':
        np.savez_compressed(p/'samples.npz',time=t,trunk=tr,angle=angle)
    if stage!='train' or done:
        np.savez_compressed(p/'trace.npz',time=t,states=data,bodies=names,stress=z[:,274:280],grf=z[:,280:290],energy=z[:,-2:],angle=angle,sensors=observed)
        (p/'configuration.xml.gz').write_bytes(gzip.compress(xml,mtime=0))
    a=dict(**disp,stage=stage,id=id,num=num,on=on,wrap=s,contact=g,code=digest(cmd),token=token,
        target=target,steps=int(result['steps']),time_s=elapsed,pose_time=post,peak=peak,speed=v,angle_max=angle.max(),angle_mean=angle.mean(),
        y_max=result['max_abs_y'],y_mean=abs(tr[:,1]).mean(),z_min=result['min_z'],distance=result['travel_m'],work=result['mechanical_J'],
        metabolic=result['metabolic_J'],mean_abs=diag['mean_abs'],rms=diag['rms'],max_command=diag['max_delta'],limited=diag['limit_share'],
        delta=diag['total_delta']/diag['commands'],retry=retry,nonconv=nc,route=invalid,updates=int(diag['updates']),
        score=score,complete=done,matched=matched,stable=stable,success=success,under=peak<=100,
        seconds=time.perf_counter()-tm,stop=' | '.join(x for x in lg.decode(errors='replace').splitlines() if 'Failed' in x))
    writej(path,a)
    return a


def pairs(data):
    index={(r['num'],r['key'],r['wrap'],r['contact'],r['arm'],r['on']):r for r in data}
    assert len(index)==len(data)
    out=[]
    for (n,k,s,g,arm,on),a in index.items():
        if g=='disk':continue
        b=index[n,k,s,'disk',arm,on]
        q=[a,b]
        assert a['xml']==b['xml'] and a['code']==b['code']
        score=[r['score'] for r in q]
        out.append(dict(num=n,key=k,arm=arm,wrap=s,on=on,score=min(score)+.15*np.mean(score),posture=min(r['pose_time'] for r in q),
            time_s=min(r['time_s'] for r in q),peak=max(r['peak'] for r in q),mean_speed=np.mean([r['speed']for r in q]),rms=np.mean([r['rms'] for r in q]),
            complete=all(r['complete'] for r in q),success=all(r['success'] for r in q),passed=all(r['success'] and r['under'] for r in q),
            nonconv=sum(r['nonconv'] for r in q),route=sum(r['route'] for r in q)))
    return out
def best(tab,k):
    return [p['num'] for p in sorted([r for r in tab if r['key']==k],key=lambda r:(-r['score'],r['num']))[:8]]
def batch(n):
    t=time.perf_counter();raw,centers=plan()
    rng=np.random.default_rng(SEEDS[1])
    with ThreadPoolExecutor(n) as pool,Meter('attitude',.7) as mon:
        mon.stage='zero'
        jobs=[(raw,'zero',0,k,s,g,'P',False,np.zeros(11)) for k,s,g in itertools.product(ANIMALS,STUDIES,LAW)]
        baseline=list(pool.map(task,jobs))
        table(OUT/'zero.csv',baseline);print('matched',len(baseline),'baselines',flush=True)
        history=[];genes={};data=[];evidence=[]
        for block in range(17):
            mon.stage='train'+str(block)
            if block==0:
                proposal=2*qmc.Sobol(11,scramble=True,seed=SEEDS[0]).random_base2(7)-1.
                proposal[0::4,:3]=0;proposal[1::4,:3]=centers[0];proposal[2::4,:3]=centers[1]
                proposal[3::4,:3]=centers.mean(0)+.15*proposal[3::4,:3]
                parents=[None]*128
            else:
                proposal=[];parents=[]
                for k in ANIMALS:
                    for j in rng.choice(best(history,k),12,replace=True):
                        noise=np.r_[[.075]*3,[.4]*8]*.825**(block-1)
                        v=genes[j]+rng.normal(size=11)*noise
                        proposal.append(1.-abs((v+1.)%4.-2.));parents.append(int(j))
            jobs=[]
            for genome,p in zip(proposal,parents):
                j=len(genes)+1;genes[j]=genome
                data.append(dict(num=j,block=block,parent=p,**{'x%d'%u:y for u,y in enumerate(genome)}))
                jobs.extend((raw,'train',j,k,'original',g,'P',True,genome) for k,g in itertools.product(ANIMALS,LAW))
            table(OUT/'genomes.csv',data)
            rows=list(pool.map(task,jobs));evidence.extend(rows);history.extend(pairs(rows))
            table(OUT/'train.csv',evidence);table(OUT/'training_pairs.csv',history)
            print('batch',block,len(evidence),sum(a['complete'] for a in evidence),[(k,best(history,k)[0],round(max(a['posture'] for a in history if a['key']==k),4)) for k in ANIMALS],flush=True)
            checkpoint('attitude_batch',index=block,n=len(rows),steps=sum(a['steps'] for a in rows))
        assert len(evidence)==2048
        elites={k:best(history,k) for k in ANIMALS};panel=sorted(set(sum(elites.values(),[])))
        lock=dict(protocol=sha(OUT/'protocol.json'),cells=sha(OUT/'training_pairs.csv'),elites=elites,panel=panel,genomes=sha(OUT/'genomes.csv'))
        if (OUT/'selection.json').exists():assert readj(OUT/'selection.json')==lock
        else:writej(OUT/'selection.json',lock);checkpoint('attitude_selection',sha=sha(OUT/'selection.json'),n=len(panel)*32)
        checks=[];comparisons=[]
        for i,j in enumerate(panel):
            mon.stage='check'+str(i)
            jobs=[(raw,'check',j,k,s,g,arm,on,genes[j]) for k,s,g,arm,on in itertools.product(ANIMALS,STUDIES,LAW,'PQ',[False,True])]
            rows=list(pool.map(task,jobs));checks.extend(rows)
            comp=pairs(rows);comparisons.extend(comp)
            print('test',j,sum(a['success'] for a in comp),round(max(a['time_s']for a in comp),4),flush=True)
            table(OUT/'check.csv',checks);table(OUT/'pairs.csv',comparisons)
        allrows=baseline+evidence+checks
        out=dict(n=len(allrows),zero=len(baseline),train=len(evidence),test=len(checks),control_pairs=len(comparisons),panel=panel,
            complete=sum(a['complete'] for a in comparisons),success=sum(a['success']for a in comparisons),passed=sum(a['passed']for a in comparisons),
            steps=sum(a['steps']for a in allrows),retry=sum(a['retry'] for a in allrows),nonconv=sum(a['nonconv'] for a in allrows),
            max_control=max(a['max_command']for a in allrows),max_energy_relative=max(a['err'] for a in allrows),elapsed=time.perf_counter()-t)
        writej(OUT/'summary.json',out);print(out);checkpoint('attitude',**out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=17)
    batch(p.parse_args().threads)
