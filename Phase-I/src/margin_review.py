"""Hold kinematics fixed; test model-form, discretization and loading alternatives."""
import margin_capture as cap
from common import *
from scipy.signal import sosfilt,butter
from scipy.spatial import ConvexHull
from scipy.ndimage import label
import cupy as cp
import area_stability as fe
import filter_audit as sweep
from monitor import Meter
from argparse import ArgumentParser
OUT=cap.DIR
ANGLES=sweep.ANGLES
BANDS=[3.,4.,4.5,4.9,5.,5.1,5.5,6.,7.5,10.]
def transform(board):
    mask,ps,c=board
    y,x=np.where(mask)
    pts=(np.c_[x,y]+.5-c)*ps
    hull=ConvexHull(pts).vertices
    rr=np.deg2rad(ANGLES)
    rr=np.stack([np.cos(rr),np.sin(rr),-np.sin(rr),np.cos(rr)],axis=1).reshape(-1,2,2)
    V=pts@rr
    G=np.concatenate([np.ones((*V.shape[:2],1)),V[:,:,1:2],-V[:,:,0:1]],2)
    A=(G.transpose(0,2,1)@G)*ps.prod()
    mat=np.linalg.solve(A,G[:,hull].transpose(0,2,1)).transpose(0,2,1)
    return cp.asarray(np.ascontiguousarray(mat*1.e-6)),V
def separate(board,L):
    # A no-axial-couple limit. Parallel beams share axial load in proportion to area and
    # share curvature. The first moments vanish around each domain's own centroid.
    mask,ps,c=board
    domain,n=label(mask)
    assert n in (1,2)
    y,x=np.where(mask);p=(np.c_[x,y]+.5-c)*ps
    for j in range(n):
        ix=(domain[y,x]==j+1)
        p[ix]-=p[ix].mean(0)
    G=np.c_[np.ones(len(x)),p[:,1],-p[:,0]]
    M=(G.T@G)*ps.prod()
    C=np.linalg.solve(M,G[ConvexHull(p).vertices].T)
    result=0.
    for j in range(0,len(L),4096):result=max(result,abs(L[j:j+4096,:3]@C).max())
    return result*1.e-6
def case(k,c,g,kernel):
    tag='_'.join([k,c,g])
    out=OUT/'refine'
    out.mkdir(exist_ok=True)
    src=OUT/(tag+'.npz')
    cache=out/(tag+'.json')
    attrs=dict(src=sha(src),program=sha(__file__),kernel=sha(ROOT/'src/section_fem.cu'),angles=ANGLES.tolist(),cutoffs=BANDS)
    if cache.is_file() and readj(cache)['inputs']==attrs:return readj(cache)['result']
    start=time.perf_counter()
    analytic=[];fine=[];angles=[];series={}
    reference=readj(OUT/(tag+'.json'))['checks']
    for j,(n,board,loads) in enumerate(cap.streams(k,c,g)):
        mask,pitch,_=board
        spec=dict(key=k,control=c,ground=g,shaft=n)
        L=sosfilt(butter(2,5.,fs=10000.,output='sos'),loads,axis=0)
        T=np.ascontiguousarray(L[:,1])
        edge=fe.normal_bounds(mask,pitch,T)*1.e-6
        nodal=cap.stencil(board)
        cut=abs(T[:,:3]@nodal).max(1)*1.e-6
        split=separate(board,T)
        m,uv=transform(board)
        maximum=0.
        for freq in BANDS:
            w=L if freq==5 else sosfilt(butter(2,freq,fs=1.e4,output='sos'),loads,axis=0)
            peaks,indices=sweep.sweep(kernel,m,np.ascontiguousarray(w[:,:,:3]))
            for im,mode in enumerate(cap.MODES):
                for ia,rot in enumerate(ANGLES):
                    angles.append(dict(**spec,mode=mode,angle_deg=rot,Hz=freq,peak=peaks[ia,im],t=(indices[ia,im]+1)*1.e-4))
                if freq==5:
                    old=next(r['solver'] for r in reference if r['segment']==n and r['mode']==mode)
                    maximum=max(maximum,abs(peaks[6,im]-old))
                if freq in (4.9,5.,5.1):
                    ix=6 if freq==5 else (5 if freq<5 else 7)
                    v=sweep.direct(uv[ix],pitch.prod(),w[:,im,:3])
                    maximum=max(maximum,abs(v-peaks[ix,im]))
        assert maximum<1.e-5
        if j%3!=1:assert abs(split-cut.max())<1.e-7
        # Same moments, free warping. Refine pixels without changing the exterior boundary.
        ws=[]
        for level in (1,2,3):
            desc,xy,phi=fe.warping(mask,pitch,level)
            q,iq,nel=fe.percentile_peak(T,phi)
            a=dict(**spec,level=level,**desc,area95=q,area95_s=(iq+1)*1.e-4,evaluated=nel,bounded=len(T)-nel)
            fine.append(a);ws.append(a)
            if level==1:
                vm=fe.gpu_vm(T,phi)*1.e-6
                ids=np.unique(np.r_[np.linspace(0,len(T)-1,20).astype(int),iq,np.argmax(vm),np.argmax(edge)])
                check=fe.vm_points(T[ids],phi).max(1)*1.e-6
                err=abs(vm[ids]-check).max()
                assert err<1.e-7
                series['shaft'+str(j)]=np.c_[cut,edge,vm,T[:,3]][::10]
        analytic.append(dict(**spec,peak_MPa=cut.max(),edge_MPa=edge.max(),domains=ws[0]['domains'],isolated_MPa=split,vm_MPa=vm.max(),
            p95_1=ws[0]['area95'],p95_2=ws[1]['area95'],p95_3=ws[2]['area95'],delta23=ws[2]['area95']/ws[1]['area95']-1,
            peak_torque_Nm=abs(T[:,3]).max(),err_vm=err,err_sweep=maximum))
    np.savez_compressed(out/(tag+'.npz'),**series)
    block=dict(sections=analytic,angles=angles,fine=fine)
    writej(cache,dict(inputs=attrs,result=block))
    print(tag,round(time.perf_counter()-start,1),[round(max(r[f] for r in analytic),3) for f in ('peak_MPa','edge_MPa','isolated_MPa','p95_3')],flush=True)
    return block
def run(targets):
    t=time.perf_counter()
    kernel=cp.RawKernel((ROOT/'src/filter_audit.cu').read_text('utf8'),'sweep',options=('--std=c++17',))
    series={k:[] for k in ['sections','angles','fine']}
    summary=[];angular=[]
    with Meter('margin_review',.5) as met:
        for k,c in targets:
            cases=[];sw=[]
            for g in cap.CONTACT:
                met.stage='_'.join([k,c,g])
                row=case(k,c,g,kernel)
                cases+=row['sections'];sw+=row['angles']
                for f in series:series[f].extend(row[f])
            for freq in BANDS:
                v=[q for q in sw if q['Hz']==freq]
                angular.append(dict(key=k,control=c,Hz=freq,**{'pm'+str(a):max(q['peak'] for q in v if abs(q['angle_deg'])<=a) for a in [0,5,10,15,30]}))
            row=dict(key=k,control=c)
            for name in ['peak_MPa','edge_MPa','isolated_MPa','vm_MPa','p95_1','p95_2','p95_3','err_vm','err_sweep']:
                z=max(cases,key=lambda x:x[name])
                row[name]=z[name]
                if name in ['peak_MPa','isolated_MPa','p95_3']:row[name+'_source']=z['ground']+'_'+z['shaft']
            row.update(max_abs23=max(abs(q['delta23']) for q in cases),joint_change23=row['p95_3']/row['p95_2']-1)
            summary.append(row)
            table(OUT/'combined.csv',summary);table(OUT/'angular.csv',angular)
            for f in series:table(OUT/(f+'.csv'),series[f])
    stats=dict(scenarios=len(summary),sections=len(series['sections']),angular_trials=len(series['angles']),fem=len(series['fine']),
        elements=sum(r['elements'] for r in series['fine']),maximum_weak_residual=max(r['weak_residual'] for r in series['fine']),
        maximum_torque_residual=max(r['torque_residual'] for r in series['fine']),maximum_abs_change23=max(r['max_abs23'] for r in summary),
        err_equivalent=max(r['err_vm'] for r in summary),err_normal=max(r['err_sweep'] for r in summary),seconds=time.perf_counter()-t)
    writej(OUT/'review.json',stats);checkpoint('margin_review',**stats);print(stats)
if __name__=='__main__':run(cap.TARGETS)