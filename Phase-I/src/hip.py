"""Free trunk with reciprocal recruitment at the hip. Independent branch of attitude study."""
from attitude import ANIMALS,STUDIES,LAW,initial,prescribe,digest,fb
from common import *
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from concurrent.futures import ThreadPoolExecutor
from monitor import Meter
import itertools,xml.etree.ElementTree as ET,functools,gzip,tempfile,subprocess,argparse
OUT=RES/'hip'
PRIOR=RES/'attitude'
SEEDS=[841601,841602]
def sign_vector(k,arm):
    xml,b,m,r,V,omega,R,I=initial(k,arm)
    names=[a.get('ID')for a in b]
    z=np.load(PRIOR/'targets.npz');channels=list(z['names'])
    root=ET.fromstring(xml);s=np.zeros(78)
    def point(node):
        u=node.split();i=names.index(u[0]);return r[i]+R[i]@np.array(u[1:],float)
    rows=[]
    for node in root.findall('MUSCLE'):
        if not (node.get('OriginBodyID')=='Trunk' and 'Thigh'in node.get('InsertionBodyID') and node.get('Strap')=='TwoPoint'):continue
        a=node.get('ID');i=channels.index(a);side='Left' if a.startswith('Left') else 'Right'
        hip=point(root.find("JOINT[@ID='"+side+"HipJoint']").get('HingeAnchor'))
        o=point(node.get('Origin'));v=point(node.get('Insertion'))-o
        moment=np.cross(o-hip,v/np.linalg.norm(v))
        assert abs(moment[1])>.1 and z['sign'][i]
        s[i]=np.sign(moment[1])
        rows.append(dict(key=k,arm=arm,id=a,index=i,mx=moment[0],my=moment[1],mz=moment[2],sign=s[i]))
    assert sum(s!=0)==12 and sum(s)==0
    return s,rows
def plan():
    prior=readj(PRIOR/'selection.json')
    assert sha(PRIOR/'genomes.csv')==prior['genomes']
    genomes=readtab(PRIOR/'genomes.csv')
    choices=prior['panel']
    assert len(choices)==16
    centers=np.array([[float(genomes[j-1][f'x{i}'])for i in range(11)]for j in choices])
    orig=(PRIOR/'input.f64').read_bytes()
    rows=[];fixed=None
    for k,arm in itertools.product(ANIMALS,'PQ'):
        s,armrows=sign_vector(k,arm);rows.extend(armrows)
        if fixed is not None:assert np.array_equal(s,fixed)
        fixed=s
    blob=orig+fixed.astype('<f8').tobytes()
    cfg=dict(prior=sha(PRIOR/'selection.json'),centers=choices,genes=prior['genomes'],input=digest(blob),
      code={x:sha(ROOT/'src'/x)for x in ['hip.py','hip.h','launch.py','retry.h']},method=sha(ROOT/'docs/髋部反馈.md'),
      executables={s+'_'+g:sha(ROOT/'third_party'/f'hip_{s}_{g}.exe')for s,g in itertools.product(STUDIES,LAW)},
      seeds=SEEDS,targets=ANIMALS,initial=96,cycles=36,batch=32,n=4992,fit=5.5,check=10.,elite=8,gain_limit=1.,activation=.15)
    path=OUT/'protocol.json'
    if path.exists():assert cfg==readj(path)
    else:
        table(OUT/'directions.csv',rows);(OUT/'input.f64').write_bytes(blob)
        writej(path,cfg);checkpoint('hip_lock',sha=sha(path),train=4992)
    assert (OUT/'input.f64').read_bytes()==blob
    return blob,centers,choices

def task(args):
    raw,stage,num,k,s,g,arm,mode,X,prior=args
    id=f'H{num:04}_{k}_{s}_{g}_{arm}_'+mode
    p=OUT/stage/id;p.mkdir(exist_ok=True,parents=True)
    tm=time.perf_counter()
    xml,disp=prescribe(k,arm,X[:3])
    gain=X[3:].copy()
    if mode=='off':gain[:]=0.
    if mode=='base':gain[8:]=0.
    cmd=raw+np.asarray(gain,dtype='<f8').tobytes()
    exe=ROOT/'third_party'/f'hip_{s}_{g}.exe'
    target=5.5 if stage=='train' else 10.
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
        observed=np.fromfile(w/'sensors.f64','<f8').reshape(-1,15)
        assert diag['updates']==len(observed) and 58*diag['steps']==diag['commands'] and diag['max_delta']<.15000001
        assert diag['steps']==result['steps'] and (observed[:25,5:]==0.).all()
        invalid=sum(len(f.read_text().splitlines()) for f in w.glob('*_invalid.txt'))
        t=z[:,0];tr=data[:,names.index('Trunk')]
        if s=='balanced':assert float(readtab(w/'wrench_summary.csv')[0]['error_Nm'])<1.e-5
        if stage=='train' and num<=16:
            old=PRIOR/'check'/f'B{prior:03}_{k}_{s}_{g}_{arm}_on'
            with np.load(old/'trace.npz') as z0:
                assert np.array_equal(z0['states'],data) and np.array_equal(z0['energy'],z[:,-2:])
        if stage=='check' and mode=='full' and arm=='P' and s=='original':
            with np.load(OUT/'train'/id/'samples.npz')as z0:
                assert np.array_equal(z0['trunk'],tr[:len(z0['time'])])
        if mode=='off':assert not diag['max_delta']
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
    a=dict(**disp,stage=stage,id=id,num=num,mode=mode,prior=prior,wrap=s,contact=g,code=digest(cmd),token=token,
        target=target,steps=int(result['steps']),time_s=elapsed,pose_time=post,peak=peak,speed=v,angle_max=angle.max(),angle_mean=angle.mean(),
        y_max=result['max_abs_y'],y_mean=abs(tr[:,1]).mean(),z_min=result['min_z'],distance=result['travel_m'],work=result['mechanical_J'],
        metabolic=result['metabolic_J'],mean_abs=diag['mean_abs'],rms=diag['rms'],max_command=diag['max_delta'],limited=diag['limit_share'],
        delta=diag['total_delta']/diag['commands'],retry=retry,nonconv=nc,route=invalid,updates=int(diag['updates']),
        score=score,complete=done,matched=matched,stable=stable,success=success,under=peak<=100,
        seconds=time.perf_counter()-tm,stop=' | '.join(x for x in lg.decode(errors='replace').splitlines() if 'Failed' in x))
    writej(path,a)
    return a


def pairs(data):
    index={(r['num'],r['key'],r['wrap'],r['contact'],r['arm'],r['mode']):r for r in data}
    assert len(index)==len(data)
    out=[]
    for (n,k,s,g,arm,mode),a in index.items():
        if g=='disk':continue
        b=index[n,k,s,'disk',arm,mode]
        q=[a,b]
        assert a['xml']==b['xml'] and a['code']==b['code']
        score=[r['score'] for r in q]
        out.append(dict(num=n,key=k,arm=arm,wrap=s,mode=mode,score=min(score)+.15*np.mean(score),posture=min(r['pose_time'] for r in q),
            time_s=min(r['time_s'] for r in q),peak=max(r['peak'] for r in q),mean_speed=np.mean([r['speed']for r in q]),rms=np.mean([r['rms'] for r in q]),
            complete=all(r['complete'] for r in q),success=all(r['success'] for r in q),passed=all(r['success'] and r['under'] for r in q),
            nonconv=sum(r['nonconv'] for r in q),route=sum(r['route'] for r in q)))
    return out

def leaders(tab,k):
    return [int(p['num']) for p in sorted([r for r in tab if r['key']==k],key=lambda r:(-float(r['score']),int(r['num'])))[:10]]
def main(n):
    start=time.perf_counter();raw,centers,legacy=plan()
    rng=np.random.default_rng(SEEDS[1]);X={};data=[];history=[];genes=[];check=[];valid=[]
    with ThreadPoolExecutor(n) as pool,Meter('hip',1.) as mon:
        for b in range(37):
            mon.stage='batch_'+str(b);q=[];jobs=[]
            if b==0:
                for level in (0.,-.5,-.25,.25,.5,None):
                    new=qmc.Sobol(4,scramble=True,seed=SEEDS[0]).random_base2(4)*2.-1.
                    for i,j in enumerate(legacy):
                        v=new[i] if level is None else [0.,0.,level,0.]
                        q.append((np.r_[centers[i],v],None,None,0.,0.,j))
            else:
                for k in ANIMALS:
                    breed=leaders(history,k)
                    for i in range(16):
                        a,h=[int(f)for f in rng.choice(breed,2,replace=True)]
                        t=rng.uniform(0.,.5)if rng.random()<.3 else 0.
                        sd=rng.choice([.3,1.,2.75],p=[.15,.70,.15])*(.88**((b-1)%12))*.68**((b-1)//12)
                        v=(1.-t)*X[a]+t*X[h]+np.r_[[.025]*3,[.24]*12]*sd*rng.normal(size=15)
                        q.append((1.-abs((v+1.)%4.-2.),a,h,t,sd,None))
            for v,a,h,t,sd,j in q:
                num=len(X)+1;X[num]=v
                genes.append(dict(num=num,block=b,parent=a,mixed=h,weight=t,sigma=sd,prior=j,**{'x%d'%i:value for i,value in enumerate(v)}))
                jobs.extend((raw,'train',num,k,'original',g,'P','full',v,j)for k,g in itertools.product(ANIMALS,LAW))
            table(OUT/'genomes.csv',genes)
            block=list(pool.map(task,jobs));data.extend(block)
            history.extend(pairs(block))
            table(OUT/'train.csv',data);table(OUT/'training_pairs.csv',history)
            print('batch',b,len(data),sum(a['complete']for a in data),[(k,leaders(history,k)[0],round(max(r['posture']for r in history if r['key']==k),4)) for k in ANIMALS],round(time.perf_counter()-start,1),flush=True)
            checkpoint('hip_batch',index=b,n=len(block),steps=sum(a['steps']for a in block))
        assert len(data)==4992
        elite={k:leaders(history,k)[:8]for k in ANIMALS};panel=sorted(set(sum(elite.values(),[])))
        setting=dict(protocol=sha(OUT/'protocol.json'),genomes=sha(OUT/'genomes.csv'),cells=sha(OUT/'training_pairs.csv'),elites=elite,panel=panel)
        if (OUT/'selection.json').exists():assert setting==readj(OUT/'selection.json')
        else:writej(OUT/'selection.json',setting);checkpoint('hip_selection',sha=sha(OUT/'selection.json'),n=len(panel)*48)
        for num in panel:
            mon.stage='check_'+str(num)
            jobs=[(raw,'check',num,k,s,g,arm,mode,X[num],genes[num-1]['prior'])for k,s,g,arm,mode in itertools.product(ANIMALS,STUDIES,LAW,'PQ',['off','base','full'])]
            block=list(pool.map(task,jobs));check.extend(block)
            valid.extend(pairs(block))
            table(OUT/'check.csv',check);table(OUT/'pairs.csv',valid)
            print('test',num,sum(a['success']for a in valid),round(max(a['posture']for a in valid),4),round(time.perf_counter()-start,1),flush=True)
        every=data+check
        summary=dict(n=len(every),train=len(data),test=len(check),panel=panel,pairs=len(valid),
              complete=sum(a['complete']for a in valid),success=sum(a['success']for a in valid),passed=sum(a['passed'] for a in valid),
              steps=sum(a['steps']for a in every),retry=sum(a['retry']for a in every),nonconv=sum(a['nonconv']for a in every),
              max_control=max(a['max_command'] for a in every),max_energy_relative=max(a['err']for a in every),elapsed=time.perf_counter()-start)
        writej(OUT/'summary.json',summary);print(summary);checkpoint('hip',**summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=27)
    main(p.parse_args().threads)
