"""Compare the actual 3-D cut surfaces near each XML plane with the serialized stress cells.
All registration is fixed from the XML, without fitting. Inputs to geometry below are in mm.
"""
from common import *
from zipfile import ZipFile
import anatomy, path_audit as pa, xml.etree.ElementTree as ET
from scipy.spatial import ConvexHull
zf=ZipFile(D/'GaitSym_Software_and_Files.zip')
files={n.split('/')[-1]:n for n in zf.namelist() if 'GaitSym Bones/' in n and n.endswith('.obj')}
z=ET.parse(raw_gait())
def joint(k):
    j=z.find("JOINT[@ID='"+pa.bones[k]+"']")
    R=pa.local(j.get('StressOrientation'))
    b1,b2=[z.find("BODY[@ID='"+j.get(f'Body{i}ID')+"']") for i in [1,2]]
    o=-nvec(b1.get('Offset'))+pa.vec(j.get('StressOrigin'))
    A=[]
    for b in [b1,b2]:
        v,f=anatomy.obj(zf.read(files[b.get('GraphicFile')]))
        pts=1000*(v-o)@R
        A.append((pts,f))
    return pa.board(j),A

import cupy as cp
OUT=RES/'mask_registration'
def section(a,dz):
    v,f=a
    # Interior of a triangular facet on two sides of the plane. No vertex falls exactly on it.
    pts=v[f]
    s=pts[:,:,2]-dz
    s0=np.min(abs(s));assert s0>1.e-9
    tri=pts[(s.min(1)<0)&(s.max(1)>0)]
    x=tri;y=np.roll(x,-1,axis=1)
    cross=(x[:,:,2]<dz)!=(y[:,:,2]<dz)
    assert (cross.sum(1)==2).all()
    L=x[cross];U=y[cross]
    V=L+(U-L)*((dz-L[:,2])/(U[:,2]-L[:,2]))[:,None]
    assert abs(V[:,2]-dz).max()<1e-7
    g=V[:,:2].reshape(-1,2,2)
    unique,n=np.unique(np.round(V[:,:2],8),axis=0,return_counts=True)
    assert (n==2).all(),(len(n),np.unique(n,return_counts=True))
    return g
def support(P):
    t=np.arange(360)*np.pi/180
    return (P@np.array([np.cos(t),np.sin(t)])).max(axis=0)
cuprog=r"""
extern "C" __global__ void dist(const double2 *pts,const int n,const double2 *ab,const int m,double *out) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n) return;
    double2 p=pts[i]; double md=1e25; bool s=false;
    for(int j=0;j<m;j++){
        double2 a=ab[2*j],b=ab[2*j+1];
        double u=b.x-a.x, v=b.y-a.y, x=p.x-a.x,y=p.y-a.y;
        if((a.y>p.y)!=(b.y>p.y))s^=(u*y/v>x);
        double t=fmax(0.,fmin(1.,(x*u+y*v)/(u*u+v*v)));
        x-=u*t;y-=v*t;md=fmin(md,x*x+y*y);
    }
    out[i]=(s?-1.:1.)*sqrt(md);
}
"""
kernel=cp.RawKernel(cuprog,'dist',options=('--fmad=false',))
def distance(g,p):
    gpu=cp.empty(len(p),'f8')
    kernel(((len(p)+127)//128,),(128,),(cp.ascontiguousarray(cp.asarray(p,dtype='f8')),np.int32(len(p)),cp.ascontiguousarray(cp.asarray(g,dtype='f8')),np.int32(len(g)),gpu))
    return gpu.get()
def reference(g,p):
    # Independent segment projection and +Y ray test, distinct from CUDA's +X test.
    v=g[:,1]-g[:,0];q=p[:,None]-g[None,:,0]
    s=np.sum(q*v,axis=2)/(v*v).sum(1)
    d=np.linalg.norm(q-v*s.clip(0.,1.)[:,:,None],axis=2).min(1)
    x,y=p.T
    a,b=g.transpose(1,0,2)
    s=(a[None,:,0]>x[:,None])!=(b[None,:,0]>x[:,None])
    yi=a[:,1]+(x[:,None]-a[:,0])*np.divide(v[:,1],v[:,0],out=np.zeros(len(v)),where=v[:,0]!=0)
    return np.where((s&(yi>y[:,None])).sum(1)%2,-d,d)
def run():
    t=time.perf_counter();OUT.mkdir(exist_ok=True)
    profiles=[];segments={};worst=0.;n=0
    x1,y1=np.mgrid[-150:150,-150:150]+.5;p=np.c_[x1.ravel(),y1.ravel()]
    for k,name in enumerate(pa.bones):
        b,a=joint(k)
        m,d,c=b
        q=pa.raster(pa.binary_fill_holes(m),p*.001,d,c)
        mid,e=pa.edges(m,d,c)
        basis=1000*np.concatenate([mid-e,mid+e])
        s=support(basis)
        segments['xml'+str(k)]=np.stack([mid-e,mid+e],axis=1)*1e3
        for i,dz in enumerate([-.5,.5,-2.,2.]):
            g=section(a[i%2],dz)
            segments[f'mesh{k}_{i}']=g
            dist=distance(g,p)
            u=support(g.reshape(-1,2))
            p99=np.quantile(abs(s-u),.99)
            err=abs(dist[::293]-reference(g,p[::293])).max()
            assert err<1e-8
            worst=max(worst,err);n+=len(p[::293])
            mask=dist<0
            profiles.append(dict(shaft=name,k=k,dz_mm=dz,n=len(g),width_mesh=u[0]+u[180],width_xml=s[0]+s[180],
                depth_mesh=u[90]+u[270],depth_xml=s[90]+s[270],avg_support_mm=abs(s-u).mean(),p99_support_mm=p99,
                worst_support_mm=max(abs(s-u)),mesh_area_mm2=mask.sum(),raster_area_mm2=q.sum(),
                jaccard=(mask&q).sum()/(mask|q).sum(),outlier_points_5mm=((dist>5)&q).sum(),mesh_unexpected_mm2=((dist<-5)&~q).sum()))
            if not i:print(name,'max support & iou',round(max(abs(s-u)),3),round(profiles[-1]['jaccard'],3))
    table(OUT/'registration.csv',profiles)
    np.savez_compressed(OUT/'segments.npz',**segments)
    rows=[];summary=[];crossings=0
    for f in sorted(pa.OUT.glob('*_crossings.npz')):
        key=f.name[:-len('_crossings.npz')]
        r=np.load(f);z=r['data'].astype('f8')
        z=z[z[:,10]>0]
        crossings+=len(z)
        allrows=[]
        for k,name in enumerate(pa.bones):
            x=z[z[:,2]==k];pts=x[:,3:5]*1.e3
            dis=np.stack([distance(segments[f'mesh{k}_{i}'],pts) for i in range(4)],axis=1)
            # Compare the same path at the same time in both coordinate systems. No tissue thickness assumed.
            new=x[:,11]>0
            deep=x[:,7]<-.005
            near=(dis.min(1)>5)&deep
            hard=new&near
            altered=np.logical_xor(x[:,8]>.005,dis.min(1)>5)
            stab=(x[:,12]>0)&hard
            def count(flag):return len(np.unique(x[flag,0]))
            rows.append(dict(animal=key,shaft=name,n=len(x),new=count(new),new_mesh=count(near),new_both=count(hard),
                stable_both=count(stab),changed_reference_points=altered.sum(),
                novel_paths='|'.join(r['names'][np.unique(x[hard,1]).astype(int)])))
            allrows.append(np.c_[x[:,0],new,near,hard,stab])
        d=np.vstack(allrows)
        summary.append(dict(animal=key,n=len(d),**{attr:len(np.unique(d[d[:,q]>0,0])) for q,attr in enumerate(['new_xml','new_mesh','new_both','angle_and_mesh'],1)}))
        print(summary[-1])
    table(OUT/'path_check.csv',rows);table(OUT/'path_summary.csv',summary)
    s=dict(n_plane_cuts=len(profiles),n_clips=len(summary),centerlines=crossings,mesh_samples=4*crossings,grid_samples=len(profiles)*len(p),reference_count=n,max_abs_error_mm=worst,seconds=time.perf_counter()-t)
    writej(OUT/'summary.json',s);checkpoint('mask_registration',**s);print(s)
if __name__=='__main__':run()
