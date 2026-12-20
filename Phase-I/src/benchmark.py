"""Isolated reproducible throughput benchmark on the actual design kernel. Run with no parallel APEX jobs."""
from engine import *
from monitor import Meter
import psutil,cupy as cp, importlib.metadata as md,io,contextlib
clock=time.perf_counter
seed=661896
def samples(n):
    x=np.random.default_rng(seed).uniform(LOW[:,None],HIGH[:,None],(N,n)).astype('f4')
    x[25]=np.rint(x[25]);x[0,:n//2]=1.
    x[:,0]=X0
    return np.ascontiguousarray(x)
def hostio():
    from subprocess import check_output
    with contextlib.redirect_stdout(io.StringIO()) as f: cp.show_config()
    (LOG/'cuda.txt').write_text(f.getvalue(),'utf8')
    data=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),python=sys.version,platform=platform.platform(),cpu=platform.processor(),
        physical=psutil.cpu_count(False),logical=psutil.cpu_count(),ram_bytes=psutil.virtual_memory().total,
        CPU_ISA=[k for k,v in np._core._multiarray_umath.__cpu_features__.items() if v],
        nv=check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,compute_cap,power.limit','--format=csv']).decode().strip(),
        compute=cp.cuda.Device().compute_capability,cpu_sha=sha(LIB),gpu_sha=sha(G),disasm=readj(BUILD/'instructions.json'),
        kernel={str(k):{kk:int(vv) for kk,vv in kernel(k).attributes.items()} for k in [False,True]})
    writej(RES/'hardware.json',data)
    return data
def accuracy(x):
    # Independent evaluation in numpy with native cbrt. Native f64 used as a second reference.
    X=x.astype('f8')
    ref=np.array(list(evaluate(X).values()))
    out=[];records=[]
    for label in ['cpu_d','cpu_f','cpu_v16','cuda_f','cuda_d']:
        db=label.endswith('_d');X1=X if db else x
        if label.startswith('cpu'):
            fn=Native(16,label.split('_')[1]);z=fn(X1);fn.close()
        else:z=gpu(X1)
        assert np.isfinite(z).all()
        feasi=ref[OUT.index('feasible')]>=1
        flip=(z[OUT.index('feasible')]>=1)!=feasi
        for j,k in enumerate(OUT):
            err=abs(z[j]-ref[j]);a=np.abs(ref[j]); unit=np.maximum(abs(ref[j,0]),1e-10)
            rel=err/np.maximum(a,1e-9*unit)
            records.append(dict(backend=label,metric=k,abs_max=err.max(),rel_max_floor_1e9=rel.max(),err_max_over_reference_scale=err.max()/unit,
                rel_p999=np.quantile(rel,.999),rel_max_feasible=rel[feasi].max(),rms=np.sqrt(np.mean(err*err))))
        out.append(dict(backend=label,n=ref.shape[1],feasible=int(feasi.sum()),flips=int(flip.sum()),max_feasible=max(r['rel_max_feasible'] for r in records if r['backend']==label),
            max_normalized_abs=max(r['err_max_over_reference_scale'] for r in records if r['backend']==label)))
    table(RES/'precision.csv',records)
    writej(RES/'precision_summary.json',out)
    return out
def benchmark(n=1048576):
    build()
    rng=samples(n)
    hostio()
    print('accuracy',accuracy(np.ascontiguousarray(rng[:,:262144])),flush=True)
    inp64=rng.astype('f8')
    times=[];rows=[]
    with Meter('bench',.05) as mon:
        def series(label,fn,reps,min_s=1.25,mult=1):
            mon.stage=label
            fn()
            start=clock();dt=[]
            while len(dt)<reps or clock()-start<min_s:
                before=clock();tm=fn()
                val=((clock()-before) if not isinstance(tm,float) else tm)/mult
                dt.append(val)
            dt=np.asarray(dt)
            stats=dict(label=label,n=n,samples=len(dt),loops=mult,median_s=np.median(dt),p10_s=np.quantile(dt,.1),p90_s=np.quantile(dt,.9),
                throughput_Mps=n/np.median(dt)*1e-6,vs_scalar32=1.)
            times.extend(dict(label=label,rep=i,sec_per_batch=e) for i,e in enumerate(dt))
            rows.append(stats);print(label,len(dt),stats['median_s'],stats['throughput_Mps'],flush=True)
        for mode,nt in [('d',1),('f',1),('v16',1),('f',16),('v16',8),('v16',16),('v16',32),('d',16)]:
            inp=inp64 if mode=='d' else rng
            f=Native(nt,mode)
            y=np.empty((len(OUT),n),dtype=f.dtype)
            series(f'cpu_{mode}_{nt}',lambda:f(inp,y),9)
            assert np.isfinite(y).all()
            f.close()
        for dtype,inp,mult in [('f',rng,32),('d',inp64,6)]:
            a=cp.asarray(inp)
            y=cp.empty((len(OUT),n),dtype=a.dtype)
            out=np.empty(y.shape,y.dtype)
            begin,end=cp.cuda.Event(),cp.cuda.Event()
            def kernel_only():
                begin.record()
                for _ in range(mult):device(a,y)
                end.record();end.synchronize()
                return float(cp.cuda.get_elapsed_time(begin,end))*1e-3
            series('cuda_'+dtype+'_event',kernel_only,11,2.,mult)
            def inclusive():
                a.set(inp)
                device(a,y)
                y.get(out=out,blocking=True)
            series('cuda_'+dtype+'_io',inclusive,13,1.5)
            assert np.isfinite(out).all()
            print('result sample',out[0,0],'bytes',a.nbytes+y.nbytes,flush=True)
    base=next(r['median_s'] for r in rows if r['label']=='cpu_f_1')
    for r in rows:r['vs_scalar32']=base/r['median_s']
    table(RES/'timings.csv',rows); table(LOG/'timing_repeats.csv',times)
    writej(RES/'benchmark.json',dict(seed=seed,n=n,input_bytes=rng.nbytes,input_sha256=hashlib.sha256(rng.tobytes()).hexdigest(),results=rows))
    checkpoint('benchmark',n=n,backends=len(rows))
if __name__=='__main__':benchmark()