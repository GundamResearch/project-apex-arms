"""Integrate each fixed XML, store raw endpoint histories and bounded tail knots.

The 4 primary and 2 transverse components per shaft are stored at every step
of the first two seconds. The post-endpoint 4-component filter stream is
retained on 1 ms chords with an independently checkable per-chord envelope.
Full solver stream hashes are retained for deterministic regeneration.
"""
from setup24 import *
from concurrent.futures import ThreadPoolExecutor,as_completed
from scipy.signal import butter,sosfilt
from scipy.spatial.transform import Rotation
from margin_capture import resolve,matrix
import shutil,io
# Upper basis amplitudes for F, Mx, My and T (the latter includes sqrt(3)).
L=np.array([.00005,.0025,.0025,.0030])
def filt(X,us):return sosfilt(butter(2,5.,fs=1.e6/us,output='sos'),X,axis=0)
def tail(Y,us):
    s=int(1000//us)
    start=int(2.e6//us)-1
    if len(Y)<=start+1:
        return np.array([],dtype=np.int32),np.empty((0,4,4)),np.empty((0,4))
    t=np.arange(start,len(Y),s,dtype=np.int32)
    if t[-1]!=len(Y)-1:t=np.r_[t,len(Y)-1]
    amp=np.zeros((len(t)-1,4))
    for h in range(1,s):
        idx=t[:-1]+h
        ok=idx<t[1:]
        r=h/(t[1:]-t[:-1])
        D=Y[idx[ok]]-(Y[t[:-1][ok]]+r[ok,None,None]*(Y[t[1:][ok]]-Y[t[:-1][ok]]))
        amp[ok]=np.maximum(amp[ok],abs(D)@L)
    return t,Y[t],amp+1.e-8
def local24(raw,config):
    n=len(raw);A=np.empty((n,4,6))
    max_error=0.;relative=0.
    for i,k in enumerate([0,2,3,5]):
        S,_=matrix(config,ORDER[k])
        r=raw[:,k,:]
        a=resolve(r,S)[:,1,:]
        X=r[:,15:19]
        delta=abs(a-X)
        max_error=max(max_error,float(delta.max(initial=0.)))
        relative=max(relative,float((delta/np.maximum(1.,abs(X))).max(initial=0.)))
        R=Rotation.from_quat(r[:,:4],scalar_first=True)
        v=R.inv().apply(r[:,4:7])@S
        assert abs(v[:,2]-a[:,0]).max(initial=0.)<1.e-5
        A[:,i,:4]=X
        A[:,i,4:]=v[:,:2]
    assert np.isfinite(A).all() and max_error<1.e-3,(max_error,relative)
    return A,max_error,relative
def job24(job,root=LIVE):
    t0=time.perf_counter()
    trial=job['trial'];dest=root/'runs'/trial;dest.mkdir(parents=True,exist_ok=True)
    us=job['us'];box=job['law']=='box'
    src=gzip.decompress(path24(job['stem']).read_bytes())
    assert dig(src)==job['source_sha']
    binary=ROOT/job['binary'];assert sha(binary)==job['exe_sha']
    meta=dest/'meta.json'
    if meta.exists():
        done=jread(meta)
        assert all(done[key]==val for key,val in job.items())
        assert sha(dest/'loads.npz')==done['load_sha']and sha(dest/'trace.npz')==done['trace_sha']
        return done
    if shutil.disk_usage(base.W).free<12*2**30:raise OSError('Insufficient local scratch headroom')
    with tempfile.TemporaryDirectory(dir=base.W,prefix='dyn24_')as tmp:
        w=Path(tmp);(w/'src.xml').write_bytes(src)
        (w/'trace.flag').write_text(str(int(5000//us)))
        (w/'axes.flag').touch()
        env=dict(os.environ,APEX_CONE_EPS='1e-11',APEX_BOX_FULL='1')
        env.pop('APEX_BOX_PASSIVE',None)
        pr=subprocess.run([binary,'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=w,
                        env=env,capture_output=True,timeout=1950)
        log=pr.stdout+pr.stderr
        (dest/'solver.log').write_bytes(log)
        assert pr.returncode==0,(trial,log[-400:])
        summary={key:float(value)for key,value in base.readtab(w/'summary.csv')[0].items()}
        n=int(summary['steps'])
        assert n>0 and abs(summary['mass_kg']-7206.495718438044)<1.e-6
        r=w/'axes.f64'
        assert r.stat().st_size==n*6*19*8
        layout=(w/'layout.txt').read_text().splitlines()
        names=[s.split()[1]for s in layout if s.startswith('body ')]
        bones=[s.split()[1]for s in layout if s.startswith('shaft ')]
        assert bones==list(ORDER) and len(names)==21
        data=np.fromfile(r,dtype='<f8').reshape(-1,6,19)
        raw_hash=hashlib.sha256(memoryview(data)).hexdigest()
        # Exclude only the solver's occasional single record beyond 10.000 s.
        count=min(n,10000000//us)
        X,error,relative=local24(data[:count],ET.fromstring(src))
        del data
        Y=filt(X[:,:,:4],us)
        two=2000000//us
        tt,ttx,ttd=tail(Y,us)
        storefirst=min(two,count)
        np.savez_compressed(dest/'loads.npz',wrench=X[:storefirst],tail_step=tt,tail_load=ttx,tail_pad=ttd)
        bins=(w/'bins.csv').read_bytes()
        (dest/'bins.csv.gz').write_bytes(gzip.compress(bins,compresslevel=3,mtime=0))
        motion=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
        states=motion[:,1:274].reshape(-1,21,13)
        # Positions and orientations suffice for path reconstruction. Keep trunk
        # velocities and a complete time series of external reaction and energy.
        np.savez_compressed(dest/'trace.npz',time=motion[:,0],bodies=names,shafts=bones,states=states[:,:,:7],
             trunk_v=states[:,names.index('Trunk'),7:],stress=motion[:,274:280],grf=motion[:,280:290],energy=motion[:,290:])
        route=sum(len(p.read_text().splitlines())for p in w.glob('*_invalid.txt'))
        nc=0;repairs=0;res=0.;free=0.
        if box:
            rec=base.readtab(w/'box.csv');repairs=len(rec)
            assert repairs==log.count(b'LCP internal error')
            (dest/'box.csv').write_bytes((w/'box.csv').read_bytes())
            if repairs:
                for name in ('events.bin','systems.bin'):
                    (dest/(name+'.gz')).write_bytes(gzip.compress((w/name).read_bytes(),compresslevel=3,mtime=0))
                res=max(float(a['repaired'])for a in rec)
                free=max(float(a['after_free'])for a in rec)
        else:
            rec=base.readtab(w/'disk.csv')[0]
            nc=int(rec['nonconv']);res=float(rec['relative_residual'])
            (dest/'disk.csv').write_bytes((w/'disk.csv').read_bytes())
        complete=bool(summary['time_s']>=10-us*2.e-8 and not summary['invalid'] and b'Failed'not in log)
        posture=bool(summary['min_z']>=2. and summary['max_sin_pitch']<.38 and summary['min_vx']>0 and summary['max_abs_y']<=1.05)
        speed=abs(summary['mean_mps']/5.56-1.)<=.03
        converged=(not nc and (not box or (res<=1.e-12 and free<=1.e-7)))
        valid=complete and posture and speed and not route and converged
        out=dict(**job,**summary,load_sha=sha(dest/'loads.npz'),trace_sha=sha(dest/'trace.npz'),
            full_axes_sha=raw_hash,bins_sha=dig(bins),wrench_error=error,relative_error=relative,
            rows=storefirst,tail_knots=len(tt),max_tail_err=float(ttd.max(initial=0.)),frames=len(motion),complete=complete,
            posture=posture,speed_ok=speed,comparable=valid,route=route,nonconv=nc,repairs=repairs,residual=res,
            free_residual=free,converged=converged,two_seconds=storefirst==two,wall_s=time.perf_counter()-t0)
    djson(meta,out)
    return out
def run(workers,limit=0):
    t=time.perf_counter()
    rec=jread(LIVE/'lock.json')
    assert rec['recorder']==sha(__file__) and rec['maps']==sha(OUT/'23_contours.json')
    jobs=rec['jobs'];items=[];fail=[]
    if limit:jobs=jobs[:limit]
    new=sum(not (LIVE/'runs'/j['trial']/'meta.json').exists()for j in jobs)
    label='24_motion'if not limit else '24_smoke'
    with Meter(label,1.)as meter,ThreadPoolExecutor(max_workers=workers)as pool:
        meter.stage='physics'
        futures={pool.submit(job24,j):j for j in jobs}
        for item in as_completed(futures):
            try:
                r=item.result();items.append(r)
                if len(items)%8==0 or len(items)<3:
                    print(len(items),'of',len(jobs),r['trial'],r['steps'],r['converged'],'elapsed %.2f'%(time.perf_counter()-t),flush=True)
                if len(items)%24==0:csvout(LIVE/'checkpoint.csv',items)
            except Exception as e:
                fail.append((futures[item]['trial'],str(e)))
                traceback.print_exc()
    if fail:
        djson(LIVE/'exceptions.json',fail)
        raise RuntimeError(fail)
    assert len(items)==len(jobs)
    if not limit:
        csvout(LIVE/'runs.csv',sorted(items,key=lambda r:r['trial']))
        (LIVE/'checkpoint.csv').unlink(missing_ok=True)
        report=dict(n=len(items),new=new,steps=sum(int(r['steps'])for r in items),
                    elapsed_s=time.perf_counter()-t,workers=workers,full=sum(r['complete']for r in items),
                    two=sum(r['two_seconds']for r in items),comparable=sum(r['comparable']for r in items),
                    repairs=sum(r['repairs']for r in items),unresolved=sum(not r['converged']for r in items))
        djson(LIVE/'summary.json',report)
        print(report,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=22);p.add_argument('--limit',type=int,default=0)
    a=p.parse_args();run(a.jobs,a.limit)
