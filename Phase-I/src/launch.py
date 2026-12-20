"""Energy-matched 3-D release. Only rigid initial twist changes, no added force or state reset."""
from common import *
import gzip,re,tempfile,subprocess,functools,itertools
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from reference import moments
from world_balance import FREE
from monitor import Meter
import feedback as fb
from concurrent.futures import ThreadPoolExecutor
from argparse import ArgumentParser
ROOTOUT=RES/'launch'
ANIMALS=['Stan-H0','RC3B-H0'];LAW=['box','disk'];RANGE=np.array([.5,.7,.4])
SAMPLES=[820341,820342,820343]
def digest(x):return hashlib.sha256(x).hexdigest()
@functools.lru_cache(None)
def initial(k,arm):
    sub=RES/('factorial/ode' if k=='Stan-H0' else 'respace/validation/ode')
    x,y=[gzip.decompress((sub/f'{k}_{arm}00_{g}_local/configuration.xml.gz').read_bytes()) for g in LAW]
    assert x==y
    xml,n=FREE.subn(b'',x);assert n==1
    b=ET.fromstring(xml).findall('BODY')
    assert len(b)==21
    def values(attr):return np.array([nvec(a.get(attr).replace('World ','')) for a in b])
    m=values('Mass')
    X=values('Position');V=values('LinearVelocity');om=values('AngularVelocity')
    Q=Rotation.from_quat(values('Quaternion'),scalar_first=True).as_matrix()
    I=Q@np.array([moments(a) for a in b])@Q.swapaxes(1,2)
    M=m.sum();r=X-(m.T@X)/M
    assert abs(M-7206.495718438044)<1e-6 and np.max(abs(m.T@r))<1e-8
    return xml,b,m,r,V,om,Q,I
def prescribe(k,arm,z):
    xml,b,m,r,V,om,Q,I=initial(k,arm)
    M=m.sum()
    def KE(v,w):return .5*float((m*v*v).sum()+np.einsum('ni,nij,nj->',w,I,w))
    def ang(v,w):return np.sum(np.cross(r,m*v)+np.einsum('nij,nj->ni',I,w),axis=0)
    value=np.array(z,dtype=float)
    assert np.max(abs(value))<=1.+1e-12
    vy,ox,oz=value*RANGE;w=np.array([ox,0.,oz])
    U=V+np.cross(w,r)+[0.,vy,0.]
    O=om+w;vx=float((m.T@V)[0,0]/M)
    kinetic=KE(V,om);extra=KE(U,O)-kinetic
    forward=np.sqrt(vx**2-2*extra/M);dv=forward-vx
    U[:,0]+=dv
    rel=abs(KE(U,O)-kinetic)/kinetic
    cv=((m.T@(U-V))/M)[0]
    assert rel<1e-12 and np.max(abs(cv-np.array([dv,vy,0.])))<1e-10
    H=ang(U,O)-ang(V,om)
    def vec(a):return (' '.join('%.17g'%u for u in a)).encode()
    updated=xml
    if np.any(value):
        for tag,tab in [('LinearVelocity',U),('AngularVelocity',O)]:
            nums=iter(tab)
            pat=rb' '+tag.encode()+rb'="[^"]+"'
            updated,hits=re.subn(pat,lambda q:b' '+tag.encode()+b'="'+vec(next(nums))+b'"',updated)
            assert hits==21
        parsed=ET.fromstring(updated).findall('BODY')
        for i,a in enumerate(parsed):
            assert a.get('ID')==b[i].get('ID')
            assert np.array_equal(nvec(a.get('LinearVelocity')),U[i]) and np.array_equal(nvec(a.get('AngularVelocity')),O[i])
    values=dict(key=k,arm=arm,z0=value[0],z1=value[1],z2=value[2],dVy=vy,dWx=ox,dWz=oz,dVx=dv,Vx=forward,E0=kinetic,
          err=rel,dHx=H[0],dHy=H[1],dHz=H[2],xml=digest(updated))
    return updated,values
def protocol():
    fb.set_reference()
    initial_files={k+'_'+s:digest(initial(k,s)[0]) for k,s in itertools.product(ANIMALS,'PQ')}
    for k in ANIMALS:assert digest(initial(k,'P')[0])==readj(RES/f'world/free/{k}_S4_box/audit.json')['xml']
    files={i+'_'+j:sha(ROOT/'third_party'/f'{i}_{j}.exe') for i,j in itertools.product(['multirate','couple'],LAW) if i=='couple'}
    files.update({f'multirate_{j}':sha(ROOT/'third_party'/f'multirate_{j}_local.exe') for j in LAW})
    plan=dict(initial=initial_files,method=sha(ROOT/'docs/等动能起步.md'),controller=sha(fb.DATA),codes=files,
        subjects=ANIMALS,limits=RANGE.tolist(),laws=LAW,seeds=SAMPLES,n_fixed=128,n_adaptive=128,
        total_train=1024,drive='S4',arm='P',duration=3.,validation_duration=10.,validation_arms=['P','Q'],
        validation_controls=['S4','G19'],validation_wrap=['original','balanced'],top=8,score='min then mean over contacts, see src/launch.py')
    p=ROOTOUT/'protocol.json'
    if p.exists():assert readj(p)==plan
    else:writej(p,plan);checkpoint('launch_lock',sha=sha(p),n=plan['total_train'])
    return plan
def trial(args):
    num,k,params,g,arm,ctrl,wrap,phase=args
    label=f'L{num:03d}_{k}_{g}_{arm}_{ctrl}_{wrap}'
    directory=ROOTOUT/phase/label;directory.mkdir(exist_ok=True,parents=True)
    duration=3. if phase=='train' else 10.
    raw,ledger=prescribe(k,arm,params)
    buf=np.r_[fb.BASE_T,4.,.04,.05,.024,.1,fb.WT,fb.BINS.ravel()].astype('<f8').tobytes() if ctrl=='G19' else b''
    exe=ROOT/'third_party'/(f'multirate_{g}_local.exe' if wrap=='original' else f'couple_{g}.exe')
    token=digest(raw+buf+sha(exe).encode()+str(duration).encode())
    path=directory/'audit.json'
    if path.exists() and readj(path)['token']==token:return readj(path)
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=W,prefix='release_') as td:
        w=Path(td)
        (w/'src.xml').write_bytes(raw);(w/'trace.flag').write_text('50')
        if buf:(w/'feedback.f64').write_bytes(buf)
        proc=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit',str(duration),'--runTimeLimit','2'],cwd=w,check=True,
            timeout=400,env=dict(os.environ,APEX_CONE_EPS='1e-11'),capture_output=True)
        log=proc.stdout+proc.stderr
        (directory/'solver.log').write_bytes(log)
        sm={a:float(b) for a,b in readtab(w/'summary.csv')[0].items()}
        order=[x.split()[1] for x in (w/'layout.txt').read_text().splitlines() if x.startswith('body ')]
        z=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
        invalid=sum(len(f.read_text().splitlines()) for f in w.glob('*_invalid.txt'))
        nc=int(readtab(w/'disk.csv')[0]['nonconv']) if g=='disk' else 0
        if wrap=='balanced':
            corr=readtab(w/'wrench_summary.csv')[0]
            assert float(corr['error_Nm'])<.001 and corr['passive']=='0'
        data=z[:,1:274].reshape(-1,21,13)
        if num==0 and arm=='P':
            # Compare the unmodified inputs to the independently executed reference, even on early abort.
            d=RES/('world' if wrap=='original' else 'couple')/'free'/f'{k}_{ctrl}_{g}'
            with np.load(d/'trace.npz') as original:
                assert np.array_equal(data,original['states'])
                assert np.array_equal(z[:,-2:],original['energy'])
        if phase!='train' or sm['time_s']>=duration-.00001:
            np.savez_compressed(directory/'trace.npz',time=z[:,0],states=data,stress=z[:,274:280],grf=z[:,280:290],energy=z[:,-2:],bodies=order)
            (directory/'configuration.xml.gz').write_bytes(gzip.compress(raw,mtime=0))
    trunk=data[:,order.index('Trunk')]
    R=Rotation.from_quat(trunk[:,3:7],scalar_first=True).as_matrix()
    ref=initial(k,arm)[6][0]
    assert initial(k,arm)[1][0].get('ID')=='Trunk'
    vec=R@ref[1]
    angles=np.degrees(np.arctan2(np.hypot(vec[:,0],vec[:,2]),vec[:,1]))
    assert np.isfinite(angles).all()
    bad=(angles>20.)|(np.abs(trunk[:,1])>1.05)|(trunk[:,2]<2.)|(trunk[:,7]<=0.)|(abs(R[:,2,0])>=.38)
    duration_ok=sm['time_s']>=duration-2.e-6 and not sm['invalid'] and b'Failed' not in log
    pose=sm['min_z']>=2 and sm['max_abs_y']<=1.05 and sm['min_vx']>0 and sm['max_sin_pitch']<.38
    speed=sm['travel_m']/sm['time_s'];match=abs(speed/5.56-1.)<=.03
    first=float(z[np.argmax(bad),0]) if bad.any() else sm['time_s']
    peak=max(sm['peak%d'%i] for i in range(6))
    flight=sm['flight_s']
    good=duration_ok and pose and match and not invalid and not nc
    score=first+.20*sm['time_s']-.25*angles.mean()/20.-.20*np.abs(trunk[:,1]).mean()-.20*abs(speed/5.56-1.)-int(bool(invalid or nc))
    if phase=='train':
        np.savez_compressed(directory/'samples.npz',time=z[:,0],trunk=trunk,angle=angles)
    ra=dict(**ledger,trial=label,num=num,contact=g,control=ctrl,wrap=wrap,phase=phase,target=duration,steps=int(sm['steps']),
        simulated=sm['time_s'],pose_time=first,complete=bool(duration_ok),posture=pose,matched=match,valid=bool(good),
        balanced=bool(good and not bad.any()),peak=peak,under=peak<=100,
        speed=speed,travel=sm['travel_m'],lateral=sm['max_abs_y'],height=sm['min_z'],pitch=sm['max_sin_pitch'],tilt=angles.max(),
        tilt10=float(z[np.argmax(angles>10),0]) if (angles>10).any() else None,
        tilt20=float(z[np.argmax(angles>20),0]) if (angles>20).any() else None,
        avg_tilt=angles.mean(),vx_min=sm['min_vx'],flight=flight,
        stop=' | '.join(s for s in log.decode(errors='replace').splitlines() if 'Failed' in s),route=invalid,nonconv=nc,
        score=score,seconds=time.perf_counter()-start,token=token)
    writej(path,ra)
    return ra
def summarize(data):
    lookup={(a['num'],a['key'],a['contact'],a['arm'],a['control'],a['wrap']):a for a in data}
    assert len(lookup)==len(data)
    records=[]
    for (num,k,g,arm,ctrl,wrap),a in lookup.items():
        if g!='box':continue
        b=lookup[num,k,'disk',arm,ctrl,wrap]
        assert a['xml']==b['xml']
        both=[a,b];v=[x['score'] for x in both]
        records.append(dict(num=num,key=k,arm=arm,control=ctrl,wrap=wrap,worst=min(v),avg=np.mean(v),score=min(v)+.15*np.mean(v),
          simulated=min(x['simulated'] for x in both),pose_time=min(x['pose_time'] for x in both),angle=max(x['tilt'] for x in both),
          peak=max(x['peak'] for x in both),complete=all(x['complete'] for x in both),motion=all(x['valid'] for x in both),
          balanced=all(x['balanced'] for x in both),passed=all(x['balanced'] and x['under'] for x in both),
          box_s=a['simulated'],disk_s=b['simulated'],box_score=v[0],disk_score=v[1]))
    return records
def choose(data,k,n):
    return [a['num'] for a in sorted([r for r in data if r['key']==k],key=lambda q:(-q['score'],q['num']))[:n]]
def run(count,training=True):
    t=time.perf_counter();cfg=protocol()
    cells=[];history=[];genomes={0:np.zeros(3)}
    rng=np.random.default_rng(SAMPLES[2])
    with Meter('launch' if training else 'launch_check',.6) as m,ThreadPoolExecutor(count) as pool:
        if training:
            for block in range(10):
                m.stage='train'+str(block)
                if block<=1:
                    proposals=(2*qmc.Sobol(3,scramble=True,seed=SAMPLES[block]).random_base2(6)-1)*(1 if not block else .30)
                    parents=[None]*64
                else:
                    proposals=[];parents=[]
                    for k in ANIMALS:
                        top=choose(history,k,4)
                        for label in rng.choice(top,8,replace=True):
                            sigma=.25*.61**(block-2)
                            child=genomes[int(label)]+rng.normal(size=3)*sigma
                            child=1.-abs((child+1.)%4.-2.)
                            proposals.append(child);parents.append(int(label))
                jobs=[]
                for v,p in zip(proposals,parents):
                    num=len(genomes)
                    genomes[num]=v
                    cells.append(dict(num=num,block=block,parent=p,z0=v[0],z1=v[1],z2=v[2]))
                    jobs.extend((num,k,v,g,'P','S4','original','train') for k,g in itertools.product(ANIMALS,LAW))
                table(ROOTOUT/'genomes.csv',cells)
                batch=list(pool.map(trial,jobs))
                table(ROOTOUT/f'block{block}.csv',batch)
                history.extend(summarize(batch))
                table(ROOTOUT/'train.csv',history)
                print('generation',block,len(history)*2,[(k,choose(history,k,1),round(max(r['pose_time'] for r in history if r['key']==k),3)) for k in ANIMALS],flush=True)
                checkpoint('launch_block',block=block,n=len(batch),steps=sum(r['steps'] for r in batch))
            assert len(history)==512 and len(genomes)==257
            elite={k:choose(history,k,8) for k in ANIMALS}
            panel=sorted(set([0]+elite[ANIMALS[0]]+elite[ANIMALS[1]]))
            data=dict(choices=elite,common=panel,vectors={n:genomes[n] for n in panel},protocol=sha(ROOTOUT/'protocol.json'),archive=sha(ROOTOUT/'train.csv'),
                 n=len(history)*2,steps=int(sum(float(r['steps']) for i in range(10) for r in readtab(ROOTOUT/f'block{i}.csv'))),
                 elapsed=time.perf_counter()-t)
            print(data,flush=True)
            writej(ROOTOUT/'selection.json',data);checkpoint('launch',n=data['n'],steps=data['steps'],n_validation=len(panel)*32)
        else:
            lock=readj(ROOTOUT/'selection.json')
            assert sha(ROOTOUT/'train.csv')==lock['archive'] and sha(ROOTOUT/'protocol.json')==lock['protocol']
            blocks=[];summary=[]
            for i,n in enumerate(lock['common']):
                m.stage='validate'+str(i)
                jobs=[(n,k,lock['vectors'][str(n)],g,arm,ctrl,wrap,'check') for k,g,arm,ctrl,wrap in itertools.product(ANIMALS,LAW,'PQ',['S4','G19'],['original','balanced'])]
                batch=list(pool.map(trial,jobs))
                blocks.extend(batch);summary.extend(summarize(batch));table(ROOTOUT/'runs.csv',blocks);table(ROOTOUT/'pairs.csv',summary)
                print('check',n,len(jobs),'max',max(r['simulated'] for r in batch),flush=True)
            v=dict(n=len(blocks),steps=sum(r['steps'] for r in blocks),pairs=len(summary),elapsed=time.perf_counter()-t,
              complete=sum(r['complete'] for r in summary),motion=sum(r['motion'] for r in summary),balanced=sum(r['balanced'] for r in summary),
              passed=sum(r['passed'] for r in summary),max_energy_error=max(r['err'] for r in blocks),
              selection=sha(ROOTOUT/'selection.json'),nonconv=sum(r['nonconv'] for r in blocks))
            writej(ROOTOUT/'summary.json',v);print(v);checkpoint('launch_check',**v)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--threads',type=int,default=14);p.add_argument('--train',action='store_true');p.add_argument('--validate',action='store_true')
    args=p.parse_args()
    if not args.validate:run(args.threads)
    if not args.train:run(args.threads,False)
