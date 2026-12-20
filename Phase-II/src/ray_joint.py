"""CO. Local apposition of the mounted upper arm, in metres.
Diagnostic measurements only; the archive does not identify articular patches.
"""
from rotation_menu import ref,assess_c,CN
from steer_arm import turnvector
from skeletal_bvh import axial,Tree,contact,cp,ct,cpu,gpu,ptr,arm
from io_apex import *
from functools import lru_cache
from scipy.spatial.transform import Rotation
from time import perf_counter
from device_log import Meter,sync
import numpy as np,pandas as pd
CO=CN.parent/'apposition'
def norm(a):return np.linalg.norm(a,axis=-1)
def unit(a):return a/np.maximum(norm(a)[...,None],1e-26)
def angles(x,y):return np.rad2deg(np.arccos(np.sum(x*y,axis=-1).clip(-1,1)))
def audit(v,f):
    # Boundary is not in itself a fatal problem but makes local winding worth auditing.
    e=np.stack([f,np.roll(f,-1,1)],axis=2).reshape(-1,2)
    key=np.sort(e,axis=1)@np.array([len(v),1],'i8')
    k,b,c=np.unique(key,return_inverse=True,return_counts=True)
    bal=np.bincount(b,weights=np.sign(e[:,1]-e[:,0]))
    return dict(vertices=len(np.unique(f)),triangles=len(f),n_edges=len(k),open=int(np.sum(c==1)),multi=int(np.sum(c>2)),unbalanced=int(np.sum((c>=2)&(bal!=0))))
class Bone:
    def __init__(self,x,f,axis,name):
        self.name=name
        # Remap to avoid large mostly empty accumulators.
        i,f=np.unique(f,return_inverse=True);f=f.reshape(-1,3)
        x=x[i].copy()-ref()[1][0]
        self.tr=Tree(x[f],[name],np.zeros(len(f),dtype='i4'))
        f=f[self.tr.ids]
        a,b,c=self.tr.v.transpose(1,0,2)
        self.center=(a+b+c)/3
        self.r=norm(self.center)
        self.sel=np.flatnonzero(self.r<=.1)
        n=np.cross(b-a,c-a);self.area=.5*norm(n)
        self.flat=unit(n)
        acc=np.zeros_like(x)
        for i in f.T:np.add.at(acc,i,self.flat)
        self.vert=unit(acc)[f]
        self.smooth=unit(self.vert.mean(1))
        self.facing=(self.smooth@axis>=np.cos(np.deg2rad(75.)))
        self.record=dict(name=name,**audit(x,f),minimum_area=float(self.area.min()),
             volume=float(np.sum(self.center*n)/6),nearest_vertex_mm=float(norm(x).min()*1e3),
             local_faces=len(self.sel),radii={})
        assert self.area.min()>0. and self.record['volume']>0.
        for r in (60,80,100):
            for side in ('all','toward'):
                mask=self.patch(r,side)
                self.record['radii'][side+str(r)]=dict(n=int(mask.sum()),A_cm2=float(self.area[mask].sum()*1e4))
    def patch(self,r,side):
        a=self.r<=r*.001
        return a if side=='all' else a&self.facing
    def starts(self,normal):
        return np.ascontiguousarray(np.c_[self.center[self.sel],getattr(self,normal)[self.sel]])
@lru_cache
def pair():
    V,J,*_=ref();side=unit(J[1]-J[0])
    v,f,c,q=axial();assert q[83]=='scap_corcoid_Cube' and len(v)>0
    p,tri,_,name=arm.bones()[0]
    np.testing.assert_array_equal(p,V[0]);assert name==['R_humerus']
    return Bone(p,tri,-side,'upper'),Bone(v,f[c==83],side,'girdle')
def transform(d,az,deg,xyz=(0.,0.,0.)):
    A=turnvector(float(d),float(az))
    R=Rotation.from_rotvec(np.deg2rad(float(deg))*A).as_matrix()
    return np.column_stack([R,np.array(xyz)*.001])
def flip(t):
    q=t[:,:,:3].transpose(0,2,1)
    return np.ascontiguousarray(np.dstack([q,-q@t[:,:,3:]]))
@lru_cache
def kernel(dev):
    src=(ROOT/'src/types.h').read_text()+'\n'+(ROOT/'src/mesh_margin.h').read_text().split('ENTRY void margins')[0]+'\n'+(ROOT/'src/ray_joint.h').read_text()
    if dev:return gpu(src,['contact_rays'])[0]
    f=cpu(src).contact_rays;f.restype=None
    return f
def rays(f,to,pose,normal='smooth',dev=False):
    fun=kernel(dev)
    xp=cp if dev else np
    pose=xp.asarray(pose,order='C',dtype='f8')
    emit=xp.asarray(f.starts(normal))
    n=len(pose)*len(emit)
    t=to.tr
    v,b=t.device if dev else (t.v,t.b)
    out=xp.empty((len(pose),len(emit),4),dtype='d')
    if dev:
        fun(((n+127)//128,),(128,),(emit,v,b,pose,out,np.int32(len(emit)),np.int32(t.offset),np.int32(n)))
        return out.get()
    fun(*(ptr(x) for x in (emit,v,b,pose,out)),ct.c_int(len(emit)),ct.c_int(t.offset),ct.c_int(n))
    return out
def hitinfo(f,to,pose,normal,z):
    j=z[:,:,0].astype('i4');p,k=np.where(j>=0)
    e=z[p,k];hit=j[p,k]
    n=getattr(f,normal)[f.sel[k]]
    d=np.einsum('hij,hj->hi',pose[p,:,:3],n)
    if normal=='flat':target=to.flat[hit]
    else:
        u,v=e[:,2],e[:,3]
        target=unit(np.einsum('hi,hij->hj',np.c_[1.-u-v,u,v],to.vert[hit]))
    angle=np.full(j.shape,180.);angle[p,k]=angles(-d,target)
    return j,z[:,:,1]*1.e3,angle
def report(f,to,pose,normal,z,radii=(60,80,100),sides=('all','toward')):
    j,gap,alpha=hitinfo(f,to,pose,normal,z)
    # Use the same rest-face attribution with both normal estimators.
    weights=f.area[f.sel]*1e4
    def area(v):return v@weights
    for r in radii:
        for side in sides:
            ii=f.patch(r,side)[f.sel]
            A=float(weights[ii].sum())
            pair=(j>=0)&ii[None,:]&to.patch(r,side)[j]
            h=area(pair)
            def avg(v):return np.divide(area(v*pair),h,out=np.full(len(h),np.nan),where=h>0)
            d=dict(emit=f.name,normal=normal,face=side,radius=r,total_cm2=A,hits=pair.sum(1),overlap=h/A,
                gap=avg(gap),angle=avg(alpha))
            for size in (20,40,60):
                close=pair&(gap<=size)&(alpha<=45.)
                d['A'+str(size)]=area(close)
                d['p'+str(size)]=area(close)/A
            yield pd.DataFrame(d)
if __name__=='__main__':
    h,s=pair()
    print(h.record,s.record,flush=True)
    m=np.stack([transform(*q) for q in [(0,0,0),(0,0,60),(20,320,60),(6,320,60)]])
    for a,b,t in [(h,s,m),(s,h,flip(m))]:
        z=rays(a,b,t)
        zz=rays(a,b,t,dev=True)
        print('max',abs(z-zz).max(),flush=True)
        for r in report(a,b,t,'smooth',z,[80]):print(r.round(3).to_string(index=False))
