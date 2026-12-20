"""Replay *fixed* measured solver wrenches. No feedback on kinematics is implied.
Angular sweep = rotate the bitmap about its long axis relative to each trial's wrench.
Repeat with a range of low-pass cutoffs including raw. Original equations are unchanged.
"""
from lab_data import *
from monitor import Meter
import cupy as cp
OUT=RES/'filter_audit'
ANGLES=np.arange(-30,31,5)
HZ=[3.,4.,5.,6.,7.5,10.,15.,25.,0.]
def stencil(mask,ps):
    y,x=np.where(mask)
    pts=np.c_[x-x.mean(),y-y.mean()]*ps
    hull=ConvexHull(pts).vertices
    # Angle is defined for the transformed loading coordinates, not a second physical orientation.
    ang=np.deg2rad(ANGLES)
    rr=np.stack([np.cos(ang),np.sin(ang),-np.sin(ang),np.cos(ang)],axis=-1).reshape(-1,2,2)
    uv=np.einsum('pj,aji->api',pts,rr)
    G=np.concatenate([np.ones((*uv.shape[:2],1)),uv[:,:,1:2],-uv[:,:,0:1]],2)
    A=(G.transpose(0,2,1)@G)*(ps*ps)
    return np.ascontiguousarray(np.linalg.solve(A,G[:,hull,:].transpose(0,2,1)).transpose(0,2,1)*1.e-6),pts,uv
def loads(reg):
    k=reg['load']
    f=RES/'axes/4_wrenches.npz' if k=='Stan' else RES/'captured'/k/'raw.npz'
    z=np.load(f);data=z['raw'];labels=list(z['names'])
    for j,n in enumerate(BONES):
        raw=data[:,labels.index(n)]
        S=matq(GS.find("JOINT[@ID='"+n+"']").get('StressOrientation'))
        R=Rotation.from_quat(raw[:,:4],scalar_first=True).as_matrix()
        f=raw[:,4:7];tau=raw[:,7:10]-np.cross(raw[:,10:13],f)
        f0=np.einsum('tij,tj->ti',R,f)@S.T
        t0=np.einsum('tij,tj->ti',R,tau)@S.T
        a=np.c_[f0[:,2],t0[:,:2]]
        f1=np.einsum('tji,tj->ti',R,f)@S
        t1=np.einsum('tji,tj->ti',R,tau)@S
        b=np.c_[f1[:,2],t1[:,:2]]
        if raw.shape[1]>=19:assert abs(b-raw[:,15:18]).max()<1e-4
        yield j,n,np.ascontiguousarray(np.stack([a,b],axis=1))
def sweep(ker,mat,L):
    m,h,_=mat.shape
    # Do not cross projection boundaries in a block; pad each run with zeros to a block multiple.
    count=(len(L)+255)//256;z=np.pad(L.transpose(1,0,2),((0,0),(0,count*256-len(L)),(0,0)))
    z=np.ascontiguousarray(z.reshape((-1,3)))
    n=len(z);chunks=n//256
    maxima=cp.empty((m,chunks),'f8');idx=cp.empty((m,chunks),'i4')
    ker((chunks,m),(256,),(cp.asarray(z),mat,np.int32(n),np.int32(h),np.int32(chunks),maxima,idx))
    maxima=cp.asnumpy(maxima).reshape(m,2,count)
    idx=cp.asnumpy(idx).reshape(m,2,count)
    ids=maxima.argmax(2)[:,:,None]
    best=np.take_along_axis(idx,ids,axis=2).squeeze(-1)
    best[:,1]-=count*256
    assert (best<len(L)).all()
    return maxima.max(2),best
def direct(pts,dA,L):
    # Explicit centroid / unsymmetric bending, separate from the Gram solve.
    y=pts[:,1];x=pts[:,0]
    xx=x@x*dA;yy=y@y*dA;xy=x@y*dA
    ix=ConvexHull(pts).vertices
    ax=(L[:,1]*xx+L[:,2]*xy)/(xx*yy-xy*xy)
    ay=-(L[:,2]*yy+L[:,1]*xy)/(xx*yy-xy*xy)
    q=(L[:,0,None]/(dA*len(x))+ax[:,None]*y[ix]+ay[:,None]*x[ix])
    return np.abs(q).max()*1.e-6
def main():
    OUT.mkdir(exist_ok=True)
    regs=registry()[0]
    start=time.perf_counter()
    rows=[];checks=[];sums=[];sets=[]
    ker=cp.RawKernel((ROOT/'src/filter_audit.cu').read_text('utf8'),'sweep',options=('--std=c++17',))
    with Meter('filter_audit',.10) as mon:
        for name,reg in regs.items():
            mon.stage=name
            # Verify against the independent GaitSym 5 Hz maxima.
            records={m:readj(folder(reg['records']['nominal'],m)/'meta.json')['summary'] for m in ['published','local']}
            masks=get_masks(reg['pattern'])
            block=np.zeros((len(HZ),len(ANGLES),2,6))
            for (mask,dx),(j,n,loads0) in zip(masks,loads(reg)):
                pitch=dx*np.sqrt(reg['area'][j%3])
                B,pts,transformed=stencil(mask,pitch)
                gb=cp.asarray(B)
                for fidx,hz in enumerate(HZ):
                    z=loads0 if hz==0 else sosfilt(butter(2,hz,fs=10000.,output='sos'),loads0,axis=0)
                    vmax,vtime=sweep(ker,gb,z)
                    block[fidx,:,:,j]=vmax
                    for mi,m in enumerate(['published','local']):
                        for i,angle in enumerate(ANGLES):
                            rows.append(dict(animal=name,shaft=n,projection=m,cutoff_Hz=hz,angle_deg=angle,peak_MPa=vmax[i,mi],time_s=(vtime[i,mi]+1)/10000))
                        if (hz==5 or hz==0 and j==1):
                            ai=6 if hz else 0
                            ref=direct(transformed[ai],pitch**2,z[:,mi,:])
                            checks.append(dict(animal=name,shaft=n,projection=m,cutoff_Hz=hz,angle_deg=ANGLES[ai],direct=ref,cuda=vmax[ai,mi],err_MPa=abs(ref-vmax[ai,mi])))
            for fi,hz in enumerate(HZ):
                for mi,m in enumerate(['published','local']):
                    cur=block[fi,:,mi];idx=np.unravel_index(cur.argmax(),cur.shape)
                    sums.append(dict(animal=name,projection=m,cutoff_Hz=hz,base_MPa=cur[6].max(),shaft=BONES[cur[6].argmax()],min_angle_peak=cur.max(1).min(),worst_10=cur[4:9].max(),worst_15=cur[3:10].max(),worst_30=cur.max(),worst_shaft=BONES[idx[1]],worst_angle_deg=ANGLES[idx[0]]))
                    if hz==5:
                        assert abs(cur[6].max()-records[m]['peak_MPa'])<2.e-5,(m,cur[6].max(),records[m]['peak_MPa'])
                v=block[fi].max((1,2))
                sets.append(dict(animal=name,cutoff_Hz=hz,base_MPa=v[6],worst_10=v[4:9].max(),worst_15=v[3:10].max(),worst_30=v.max(),n_angles_lt100=sum(v<=100),best_coherent=v.min()))
            print(name,[round(float(s['base_MPa']),2) for s in sets[-len(HZ):]],flush=True)
            table(OUT/'summary.csv',sums)
    table(OUT/'combined.csv',sets)
    table(OUT/'checks.csv',checks)
    table(OUT/'shaft_sweep.csv',rows)
    maxerr=max(r['err_MPa'] for r in checks)
    assert maxerr<1.e-6
    res=dict(cases=len(rows),n_times=len(loads0),n_cpu_checks=len(checks),err_abs_MPa=maxerr,filter='causal Butterworth, 2 poles. 0 Hz designates unfiltered input.',angles=ANGLES,cutoff=HZ,
        span=30,step=5,seconds=time.perf_counter()-start)
    writej(OUT/'report.json',res)
    print(res);checkpoint('filter_sensitivity',**res)
if __name__=='__main__':main()