"""Replay the rare nonconvergences, preserve the previous table, inspect saved equations."""
from common import *
import gzip,shutil,subprocess,tempfile,math
from launch import prescribe
import feedback as fb
from monitor import Meter
from check_disk import independent
from concurrent.futures import ThreadPoolExecutor
OUT=RES/'retry'
def trials():
    items=[]
    values=sum([readtab(RES/f'launch/block{i}.csv') for i in range(10)],[])+readtab(RES/'launch/runs.csv')
    for a in values:
        if int(a['nonconv'])==0:continue
        assert a['contact']=='disk'
        raw,data=prescribe(a['key'],a['arm'],[float(a[v]) for v in ['z0','z1','z2']])
        assert data['xml']==a['xml']
        buf=np.r_[fb.BASE_T,4.,.04,.05,.024,.1,fb.WT,fb.BINS.ravel()].astype('<f8').tobytes() if a['control']=='G19' else b''
        items.append((a['phase']+'_'+a['trial'],raw,buf,'multirate_disk_local' if a['wrap']=='original' else 'couple_disk',
                       float(a['target']),int(a['steps']),float(a['peak']),int(a['nonconv']),a['phase'],a['trial']))
    for r in readtab(RES/'respace_holdout/paired.csv'):
        if int(r['nonconv'])==0:continue
        assert r['control']=='S4'
        for proj in ['published','local']:
            tag=r['key']+'_'+r['case']+'_disk_'+proj
            prefix=RES/'respace_holdout/ode'/tag
            info=readj(prefix/'meta.json')['summary']
            raw=gzip.decompress((prefix/'configuration.xml.gz').read_bytes())
            items.append((tag,raw,b'','cone_'+proj,10.,int(info['steps']),float(info['peak_MPa']),int(info['cone_nonconv']),'retained',tag))
    return items
def run(args):
    f,active=args
    label,xml,buf,program,target,prior,peak,trouble,phase,tag=f
    exe=ROOT/'third_party'/('retry_'+program+'.exe')
    id=('repair_' if active else 'observe_')+label
    folder=OUT/'runs'/id;folder.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,APEX_CONE_EPS='1e-11')
    env.pop('APEX_RETRY_ON',None)
    if active:env['APEX_RETRY_ON']='1'
    st=time.perf_counter();checks=[]
    with tempfile.TemporaryDirectory(dir=W,prefix='apx_retry_') as td:
        w=Path(td)
        (w/'src.xml').write_bytes(xml);(w/'trace.flag').write_text('50')
        if buf:(w/'feedback.f64').write_bytes(buf)
        p=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit',str(target),'--runTimeLimit','2'],cwd=w,
             env=env,capture_output=True,timeout=400,check=True)
        log=p.stdout+p.stderr;(folder/'solver.log').write_bytes(log)
        (folder/'configuration.xml.gz').write_bytes(gzip.compress(xml,mtime=0))
        if buf:(folder/'feedback.f64').write_bytes(buf)
        (folder/'disk.csv').write_bytes((w/'disk.csv').read_bytes())
        s={k:float(v) for k,v in readtab(w/'summary.csv')[0].items()}
        d=readtab(w/'disk.csv')[0]
        motion=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
        np.savez_compressed(folder/'trace.npz',motion=motion)
        high=max(s['peak'+str(n)] for n in range(6))
        steps=int(s['steps'])
        if not active:
            assert steps==prior and abs(high-peak)<1.e-8 and int(d['nonconv'])==trouble,(id,steps,prior,high,peak,d['nonconv'],trouble)
            if phase!='retained':
                old=RES/'launch'/phase/tag
                if phase=='check':
                    with np.load(old/'trace.npz') as z:assert np.array_equal(motion[:,1:274],z['states'].reshape(-1,273))
                else:
                    keys=[l.split()[1] for l in (w/'layout.txt').read_text().splitlines() if l.startswith('body ')]
                    with np.load(old/'samples.npz') as z:assert np.array_equal(motion[:,1:274].reshape(-1,21,13)[:,keys.index('Trunk')],z['trunk'])
        rows=(w/'exception.dat').read_text().splitlines()
        for i,line in enumerate(rows):
            call,n,k,start_err,end_err,method=line.split()
            name=f'contact_{i:03d}.bin'
            blob=(w/name).read_bytes()
            (folder/name).write_bytes(blob)
            score=independent(blob,name)
            checks.append(dict(id=id,repair=active,call=int(call),before=float(start_err),after=float(end_err),method=int(method),**score))
        assert len(checks)==int(d['samples'])>0
        table(folder/'steps.csv',checks)
        r=dict(id=id,phase=phase,tag=tag,repair=active,bin=program,xml=hashlib.sha256(xml).hexdigest(),coef_file=hashlib.sha256(buf).hexdigest(),
             target=target,steps=steps,time_s=s['time_s'],prior_steps=prior,prior_peak=peak,peak=high,stop='contact' if b'contact abort' in log else 'limit',
             nonconv=int(d['nonconv']),residual=float(d['relative_residual']),before=trouble,flagged=len(checks),seconds=time.perf_counter()-st)
        writej(folder/'audit.json',r)
    return r,checks
def main():
    fb.set_reference();tasks=trials()
    assert len(tasks)==8
    files={v[3]:sha(ROOT/'third_party'/('retry_'+v[3]+'.exe')) for v in tasks}
    plan=dict(inputs=[dict(tag=x[0],raw=hashlib.sha256(x[1]+x[2]).hexdigest(),steps=x[5],peak=x[6],unresolved=x[7]) for x in tasks],
        code=sha(ROOT/'src/retry.h'),build=sha(ROOT/'tools/build_retry.py'),files=files,notes=sha(ROOT/'docs/接触残差复核.md'))
    if (OUT/'protocol.json').exists():assert readj(OUT/'protocol.json')==plan
    else:writej(OUT/'protocol.json',plan);checkpoint('retry_lock',sha=sha(OUT/'protocol.json'),n=len(tasks)*2)
    t=time.perf_counter();data=[];steps=[]
    with Meter('retry',.25) as mon,ThreadPoolExecutor(8) as pool:
        for active in [False,True]:
            mon.stage='repair' if active else 'replay'
            for r,a in pool.map(run,[(q,active) for q in tasks]):
                data.append(r);steps.extend(a)
                print(r['id'],r['nonconv'],r['time_s'],r['residual'],r['peak'],flush=True)
    table(OUT/'runs.csv',data);table(OUT/'equations.csv',steps)
    for i in range(len(tasks)):
        x=data[i];y=data[i+len(tasks)]
        assert x['tag']==y['tag']
        a,b=[next(j for j in steps if j['id']==v['id']) for v in [x,y]]
        assert a['call']==b['call'] and a['before']==b['before']
    s=dict(n=len(data),unresolved_before=sum(a['nonconv'] for a in data if not a['repair']),unresolved_after=sum(a['nonconv'] for a in data if a['repair']),
           steps=sum(a['steps']for a in data),systems=len(steps),independent_strict=sum(a['strict_success']for a in steps if a['repair']),
           repaired_systems=sum(a['repair'] for a in steps),elapsed=time.perf_counter()-t)
    print(s);writej(OUT/'summary.json',s);checkpoint('retry_completed',**s)
if __name__=='__main__':main()
