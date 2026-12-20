"""R18. Reuse B17 and Q17 rows where they exist. Store additional witnesses separately."""
from combined17 import *
from recover18 import H,lock
from concurrent.futures import ThreadPoolExecutor,as_completed
import quantile17 as q17
P=H/'fields';Q=H/'percentiles'
def marks(case,body,law):
    trial=f'N_{case}_{body}_{law}_local';dst=D/'runs'/trial
    loc=dst if (dst/'wrench.json').is_file()else H/'runs'/trial
    if loc==dst:meta=readj(dst/'wrench.json')
    else:
        z=readj(loc/'summary.json')
        meta=dict(sha=z['loads'],trial=z['trial'],discrepancy=z['error'])
        assert z['source']==sha(dst/'meta.json')
    assert meta['sha']==sha(loc/'loads.npz')and meta['trial']==trial
    root=ET.fromstring(gzip.decompress((D/'inputs'/f'N_{case}_{body}'/'configuration.xml.gz').read_bytes()))
    key=readj(dst/'meta.json')
    with np.load(loc/'loads.npz')as r:
        values=r['wrench'];ids=list(r['order'])
    assert values.shape==(20000,4,4)
    idx=[0,2,3,5];assert ids==[NAMES[j]for j in idx]
    loads=sosfilt(butter(2,5.,fs=10000.,output='sos'),values,axis=0)
    bins=list(csv.DictReader(io.StringIO(gzip.decompress((dst/'bins.csv.gz').read_bytes()).decode())))[:8]
    assert len(bins)==8
    z=[]
    for i,j in enumerate(idx):
        _,board=matrix(root,NAMES[j])
        _,base=matrix(input17(body),NAMES[j])
        assert all(np.array_equal(u,v)for u,v in zip(board,base))
        v=np.ascontiguousarray(loads[:,i,:]);device=cp.asarray(v)
        K=stencil(board)
        normal=np.max(abs(v[:,:3]@K),axis=1)*1e-6
        delta=abs(normal.reshape(8,-1).max(1)-[float(r[f's{j}'])for r in bins]).max()
        assert delta<1.e-6,(trial,j,delta)
        for pitch in ((.625,)if loc==dst else(2.5,1.25,.625)):
            w,xy,phi,p=field(body,j,pitch)
            n=len(v);m=len(phi);out=cp.empty(n,'f8')
            start=cp.cuda.Event();end=cp.cuda.Event();kernel=gpukernel()
            start.record()
            kernel((n,),(256,),(device,p,out,np.int32(n),np.int32(m)))
            end.record();end.synchronize()
            ms=cp.cuda.get_elapsed_time(start,end)
            series=out.get();t=int(series.argmax())
            # Full field checked independently at seven times including both endpoints and the extremum.
            test=sorted({t,int(normal.argmax()),0,2399,9123,14207,n-1})
            truth=vm_points(v[test],phi).max(1);error=abs(truth-series[test]).max()*1e-6
            peak=vm_points(v[t],phi).ravel()
            assert error<1.e-7 and np.isfinite(series).all()
            k=int(peak.argmax());r=phi[k];s=v[t]
            name='thigh'if j%3==2 else'shank'
            z.append(dict(case=case,body=body,law=law,shaft=j,part=name,side='left'if j<3 else'right',pitch_mm=pitch,
               steps=n,points=m,visits=n*m,checks=len(test),kernel_ms=ms,error_MPa=error,stress_error_MPa=delta,
               normal_MPa=normal.max(),combined_MPa=series[t]*1e-6,at_step=t+1,point=k,q95_at_max=np.percentile(peak,95)*1e-6,
               F=s[0],Mx=s[1],My=s[2],T=s[3],p0=r[0],px=r[1],py=r[2],tau=r[3],x=xy[k,0],y=xy[k,1],
               signed_MPa=float(s[:3]@r[:3])*1e-6,shear_MPa=s[3]*r[3]*1e-6,force_sha=meta['sha'],summ_sha=sha(dst/'meta.json'),
               peak_force_error=meta['discrepancy'],J=w['J'],source=key['config']))
    return z

def inputs(key):
    c,b,l=key.split('_')
    f=D/'runs'/('N_'+key+'_local')/'loads.npz'
    if not f.is_file():f=H/'runs'/('N_'+key+'_local')/'loads.npz'
    return f
def evaluate(keys):
    P.mkdir(exist_ok=True)
    start=time.perf_counter();data=[]
    assert len(keys)==384
    script=sha(__file__);fem=sha(ROOT/'src/section_fem.py');cu=sha(ROOT/'src/section_fem.cu')
    cuda=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name']
    print('CUDA',cuda,flush=True)
    with Meter('scale18_field',1.)as m:
        for i,key in enumerate(keys):
            c,b,l=key.split('_')
            m.stage='mesh_'+b
            loc=P/(key+'.json')
            if loc.exists():
                z=readj(loc)
                assert (z['script'],z['kernel'],z['fem'])==(script,cu,fem)
                assert z['rows'][0]['force_sha']==sha(inputs(key))
            else:
                rows=marks(c,b,l)
                z=dict(script=script,kernel=cu,fem=fem,rows=rows)
                writej(loc,z)
            data.extend(z['rows'])
            if (i+1)%16==0:print('R18',i+1,len(data),round(time.perf_counter()-start,2),flush=True)
    assert len(data)==3840
    dst=H/'maxima.csv';table(dst,data)
    report=dict(rows=len(data),visits=sum(x['visits']for x in data),cpu_checks=sum(x['checks']for x in data),
       max_error=max(x['error_MPa']for x in data),max_normal=max(x['stress_error_MPa']for x in data),
       gpu_ms=sum(x['kernel_ms']for x in data),seconds=time.perf_counter()-start,sha=sha(dst))
    writej(H/'fields.json',report);checkpoint('R18_finite',**report);print(report,flush=True)
def percentile(key):
    ref=P/(key+'.json');file=Q/(key+'.json')
    lds=inputs(key)
    record=readj(ref)['rows']
    if file.is_file():
        z=readj(file)
        assert z['script']==sha(__file__) and z['q17']==sha(q17.__file__) and z['loads']==sha(lds)and z['field']==sha(ref)
        return z['rows']
    with np.load(lds)as f:v=sosfilt(butter(2,5.,fs=10000.,output='sos'),f['wrench'],axis=0)
    rows=[]
    for r in record:
        j=r['shaft'];i=[0,2,3,5].index(j);p=r['pitch_mm']
        refmesh=q17.area(r['body'],j,p)
        control=(key=='P02_B_disk' and j==0 and p==1.25)
        z=q17.optimize(np.ascontiguousarray(v[:,i,:]),refmesh,r['at_step']-1,control)
        assert z['q95']<=r['combined_MPa']+1e-7 and z['q95']+1e-7>=r['q95_at_max']
        rows.append(dict(case=r['case'],body=r['body'],law=r['law'],region=r['part'],shaft=j,pitch_mm=p,
             peak=r['combined_MPa'],at_peak=r['q95_at_max'],load=r['force_sha'],**z))
    writej(file,dict(script=sha(__file__),q17=sha(q17.__file__),loads=sha(lds),field=sha(ref),rows=rows))
    return rows
def quantiles(keys,threads):
    Q.mkdir(exist_ok=True);rows=[];now=time.perf_counter()
    with Meter('scale18_q95',1.)as m,ThreadPoolExecutor(threads)as pool:
        m.stage='prepare'
        for p,b,j in itertools.product([2.5,1.25,.625],'SLB',[0,2,3,5]):
            q17.area(b,j,p)
        m.stage='percentile'
        for i,f in enumerate(as_completed(pool.submit(percentile,key)for key in keys)):
            rows.extend(f.result())
            if(i+1)%16==0:print('R18-Q',i+1,len(rows),round(time.perf_counter()-now,3),flush=True)
    assert len(rows)==3840
    rows.sort(key=lambda r:(r['case'],r['body'],r['law'],r['shaft'],r['pitch_mm']))
    file=H/'quantiles.csv';table(file,rows)
    report=dict(rows=len(rows),exact=sum(r['unique_exact']for r in rows),timepoints=sum(r['times']for r in rows),
          largest_check=max(r['best_check']for r in rows),seconds=time.perf_counter()-now,sha=sha(file))
    writej(H/'quantile.json',report);checkpoint('R18_percentile',**report);print(report,flush=True)
if __name__=='__main__':
    cases=readj(D/'protocol.json')['cases'];lock()
    keys=['_'.join((q['case'],b,l))for q,b,l in itertools.product(cases,'SLB',['box','disk'])]
    if sys.argv[1]=='fields':evaluate(keys)
    elif sys.argv[1]=='quantile':quantiles(keys,int(sys.argv[2]))
    else:raise SystemExit(2)