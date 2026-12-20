"""B17. Carry axial, two bending and torsion components into a Q4 field.
Filtered wrenches use the recorded local projection. No extra integration is launched.
"""
from plan12 import *
from monitor import Meter
from scipy.signal import sosfilt,butter
from margin_capture import matrix,stencil
from section_fem import warping,gpukernel,vm_points
from functools import lru_cache
import cupy as cp
import csv,io
D=RES/'smooth17';R=D/'equivalent'
NAMES=readj(RES/'paired_segments/summary.json')['order']
def input17(b):
    return ET.fromstring(gzip.decompress((D/'inputs'/f'N_P01_{b}'/'configuration.xml.gz').read_bytes()))
@lru_cache(None)
def field(b,j,pitch):
    _,(bit,p,centre)=matrix(input17(b),NAMES[j])
    refine=int(round(p[0]*1000/pitch));assert abs(p[0]*1000-refine*pitch)<1e-7
    w,xy,phi=warping(bit,p,refine)
    assert w['domains']==(1 if j%3==2 else 2)
    assert w['weak_residual']<1.e-7 and w['torque_residual']<1.e-7
    out=cp.asarray(np.ascontiguousarray(phi))
    return w,xy,phi,out
def marks(case,body,law):
    trial=f'N_{case}_{body}_{law}_local';dst=D/'runs'/trial
    meta=readj(dst/'wrench.json')
    assert meta['sha']==sha(dst/'loads.npz')and meta['trial']==trial
    root=ET.fromstring(gzip.decompress((D/'inputs'/f'N_{case}_{body}'/'configuration.xml.gz').read_bytes()))
    key=readj(dst/'meta.json')
    with np.load(dst/'loads.npz')as r:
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
        for pitch in (2.50,1.25):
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
def run(partial=False):
    t0=time.perf_counter();R.mkdir(exist_ok=True)
    cases=[q['case']for q in readj(D/'protocol.json')['cases']if q['position']==1]
    assert len(cases)==16
    plans=list(itertools.product(cases,'SLB',['box','disk']))
    rows=[];new=0
    dev=cp.cuda.Device();print('Device',cp.cuda.runtime.getDeviceProperties(dev.id)['name'],dev.compute_capability,flush=True)
    with Meter('vm17',1.)as meter:
        for c,b,l in plans:
            meter.stage='field_'+b
            file=R/f'{c}_{b}_{l}.json'
            if not (D/'runs'/f'N_{c}_{b}_{l}_local'/'meta.json').exists()and partial:continue
            if file.exists():
                a=readj(file)
                assert a['script']==sha(__file__) and a['kernel']==sha(ROOT/'src/section_fem.cu')
                assert sha(D/'runs'/f'N_{c}_{b}_{l}_local'/'loads.npz')==a['rows'][0]['force_sha']
            else:
                h=marks(c,b,l)
                a=dict(script=sha(__file__),kernel=sha(ROOT/'src/section_fem.cu'),shape=sha(ROOT/'src/section_fem.py'),rows=h)
                writej(file,a);new+=1
            rows.extend(a['rows'])
            if len(rows)%64==0:print('Wrenches',len(rows)//8,'elapsed',round(time.perf_counter()-t0,2),flush=True)
    elapsed=time.perf_counter()-t0
    print('Current',len(rows)//8,new,elapsed,flush=True)
    if not rows:return
    checkpoint('B17_fields',observed=len(rows)//8,new=new,elapsed=elapsed)
    if partial:return
    assert len(rows)==768
    table(D/'equivalent.csv',rows)
    shutil.copyfile(D/'equivalent.csv',ROOT/'publication/data/B17_fields.csv')
    info=dict(wrenches=len(plans),visits=sum(r['visits']for r in rows),timed_ms=sum(r['kernel_ms']for r in rows),
        cpu_fields=sum(r['checks']for r in rows),max_gpu_MPa=max(r['error_MPa']for r in rows),
        max_stress_MPa=max(r['stress_error_MPa']for r in rows),max_transform=max(r['peak_force_error']for r in rows))
    writej(D/'combined_audit.json',info)
    checkpoint('B17_finite',sha=sha(D/'equivalent.csv'),**info)
    print('Combined',info,flush=True)
if __name__=='__main__':run('--partial'in sys.argv)