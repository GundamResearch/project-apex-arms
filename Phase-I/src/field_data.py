"""Factorized recovery of space/time stress fields on all four Gauss points of refined Q4 elements.
This uses the independent time of each peak from the 10 kHz solve, even between animation frames.
Coordinates are local to the original material centroid. Each component is in SI before export.
"""
from common import *
import margin_capture as mc, section_fem as fem
from scipy.signal import butter,sosfilt
from lab_data import pack
from validation_data import refresh
M=RES/'margin'
def basis(mask,pitch):
    record,xy,phi=fem.warping(mask,pitch,3)
    yy,xx=np.where(np.repeat(np.repeat(mask,3,0),3,1))
    centers=np.array([xx.mean(),yy.mean()])
    assert centers.shape==(2,)
    uv=np.c_[xx,yy].astype('u2')
    p=pitch/3
    d=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])/np.sqrt(12.)
    xy2=((uv-centers)[:,None,:]+d).reshape(-1,2)*p
    G=np.c_[np.ones(len(xy2)),xy2[:,1],-xy2[:,0]]
    A=(G.T@G)*(p.prod()/4.)
    B=np.linalg.inv(A)*1.e-6
    assert np.max(abs(xy-xy2))<1.e-12 and np.max(abs(G@B-phi[:,:3]*1e-6))<1.e-11
    meta=dict(elements=len(xx),c=centers,step=p,B=B,extents=[uv.min(0),uv.max(0)])
    return uv,(phi[:,3]*1e-6).astype('f4'),meta,phi
def process():
    t=time.perf_counter()
    coeff=butter(2,5.,fs=1.e4,output='sos')
    levels=[r for r in readtab(M/'fine.csv') if r['level']=='3']
    lookup={(q['key'],q['control'],q['ground'],q['shaft']):q for q in levels}
    assert len(lookup)==len(levels)==72
    sources={};arr={};props={};notes={};refs=[];cache={}
    for k,c in mc.TARGETS:
        for g in mc.CONTACT:
            name='_'.join([k,c,g])
            for j,(bone,board,h) in enumerate(mc.streams(k,c,g)):
                mask,pitch,cen=board
                sig=(mask.tobytes(),mask.shape,pitch.tobytes())
                if sig not in sources:
                    field='b'+str(len(sources))
                    sources[sig]=field
                    uv,tau,par,phi=basis(mask,pitch)
                    arr[field+'_ij']=uv;arr[field+'_tau']=tau
                    props[field]=par;cache[field]=phi
                field=sources[sig]
                phi=cache[field]
                L=sosfilt(coeff,h[:,1],axis=0)
                ref=lookup[k,c,g,bone];idx=round(float(ref['area95_s'])*1e4)-1
                T=L[idx]
                assert len(L)==100001 and len(phi)==4*int(ref['elements'])
                val=fem.vm_points(T,phi)*1.e-6
                b=float(np.percentile(val,95))
                assert abs(b-float(ref['area95']))<1.e-7
                normal=phi[:,:3]@T[:3]*1.e-6;tau=arr[field+'_tau'].astype('f8')*T[3]
                vmax=float(abs(np.hypot(normal,np.sqrt(3.)*tau)-val).max())
                ub=float(abs(arr[field+'_tau'].astype('f8')-phi[:,3]*1.e-6).max()*np.sqrt(3.)*abs(L[:,3]).max())
                assert vmax<=ub+1.e-10 and ub<1.e-3
                id='l'+str(len(notes))
                tag=name+'_'+str(j)
                arr[id]=np.ascontiguousarray(np.vstack((L[::50],T)))
                notes[tag]=dict(grid=field,id=id,peak=idx,p95=b,bone=bone)
                refs.append(dict(key=k,control=c,law=g,shaft=bone,tag=tag,load=id,grid=field,gp=len(phi),
                    step=idx+1,p95=b,normal_max=abs(normal).max(),torsional_max=abs(tau).max(),vm_max=val.max(),
                    area_gt100=np.mean(val>100.),roundoff_MPa=ub))
            print(name,len(sources),len(notes),flush=True)
    meta=dict(grids=props,records=notes,frames=2001,dt=.0001,stride=50)
    table(M/'fields.csv',refs)
    writej(M/'fields.json',meta)
    np.savez_compressed(M/'fields.npz',**arr)
    package=pack('panel_field',arr,meta)
    refresh()
    out=dict(charts=len(refs),geometries=len(props),gauss_points=sum(len(a) for a in cache.values()),
             peak_records=sum(r['gp'] for r in refs),max_bound=max(v['roundoff_MPa'] for v in refs),asset=package,elapsed=time.perf_counter()-t)
    writej(M/'field_check.json',out);checkpoint('fields',**out);print(out)
if __name__=='__main__':process()
