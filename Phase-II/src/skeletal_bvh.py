"""BV4C. Triangle contact and distances, with independent verification.
Static bounding boxes in Morton order. No original software is executed.
"""
from tangent import *
from axial_segments import axial
from functools import cached_property
SELF=OUTBV/'skeletal'
def spread(x):
    x=x.astype('u4')&1023
    x=(x|(x<<16))&0x030000ff
    x=(x|(x<<8))&0x0300f00f
    x=(x|(x<<4))&0x030c30c3
    return (x|(x<<2))&0x09249249
def ordered(V):
    # Sort on centroids, but enclose every incident face in full.
    x=V.mean(1)
    v=[spread(u) for u in (1023*(x-x.min(0))/np.maximum(np.ptp(x,axis=0),1.e-16)).T]
    return np.argsort(v[0]*4+v[1]*2+v[2],kind='stable')
class Tree:
    def __init__(self,tri,name,cl):
        self.offset=1<<(len(tri)-1).bit_length()
        idx=ordered(tri)
        self.ids=idx
        self.v=np.ascontiguousarray(tri[idx],'f8')
        self.names=np.array(name);self.cl=cl[idx]
        b=np.empty((2*self.offset,6),'f8');b[0]=0.
        b[self.offset:,:3]=1.e8;b[self.offset:,3:]=-1.e8
        leaves=b[self.offset:self.offset+len(idx)]
        leaves[:,:3]=self.v.min(1);leaves[:,3:]=self.v.max(1)
        k=self.offset
        while k>1:
            x=b[k:2*k:2];y=b[k+1:2*k:2]
            b[k//2:k,:3]=np.minimum(x[:,:3],y[:,:3])
            b[k//2:k,3:]=np.maximum(x[:,3:],y[:,3:])
            k//=2
        assert self.offset<2**29
        self.b=b
    @cached_property
    def device(self):return cp.asarray(self.v),cp.asarray(self.b)
    def label(self,k):
        return [self.names[self.cl[x]] if x>=0 else '' for x in k]
@lru_cache
def limb(j):
    v,f,c,g=arm.bones()[j]
    return Tree(v[f],g,c[f[:,0]])
@lru_cache(maxsize=1)
def axis():
    v,f,c,g=axial()
    # Cull no faces in the reported analysis.
    return Tree(v[f],g,c)
@lru_cache
def functions(dev):
    code=(ROOT/'src/types.h').read_text()+'\n'+(ROOT/'src/mesh_margin.h').read_text().split('ENTRY void margins')[0]+'\n'+(ROOT/'src/skeletal_bvh.h').read_text()
    names=['skeletal','object_test','plain_test']
    if dev:return gpu(code,names)
    lib=cpu(code)
    a=[getattr(lib,n) for n in names]
    for f in a:f.restype=None
    return a
def kernel(dev,kind,n,*args):
    f=functions(dev)[kind]
    if dev:
        f(((n+127)//128,),(128,),tuple(np.int32(x) if isinstance(x,int) else x for x in args)+(np.int32(n),))
    else:
        f(*(ct.c_int(x) if isinstance(x,int) else ptr(x) for x in args),ct.c_int(n))
def contact(a,b,frames0,dev=True,step=256):
    xp=cp if dev else np
    av=a.device[0] if dev else a.v
    bv,box=b.device if dev else (b.v,b.b)
    nt=len(av);result=[]
    for l in range(0,len(frames0),step):
        t=xp.asarray(frames0[l:l+step],order='C',dtype='f8')
        out=xp.empty((len(t),nt,2),'i4')
        kernel(dev,0,nt*len(t),av,bv,box,t,out,nt,b.offset)
        total=out[:,:,0].sum(1)
        ix=out[:,:,0].argmax(1)
        u=xp.stack([total,xp.where(total>0,ix,-1),out[xp.arange(len(t)),ix,1]],axis=1)
        result.append(u.get() if dev else u)
    return np.vstack(result)
def sphere_contact(b,d,dev=True,slack=.25):
    sides=np.array([[1./float(SIZES[s][0]),1./float(SIZES[s][1])] for s in d['shape']])
    args=np.ascontiguousarray(np.c_[d.x,d.z,sides,np.full(len(d),slack),d.b])
    bv,box=b.device if dev else (b.v,b.b)
    out=(cp if dev else np).empty((len(d),2),'f8')
    kernel(dev,1,len(d),bv,box,cp.asarray(args) if dev else args,out,b.offset)
    return out.get() if dev else out
def meets(a,b):
    # Independent Möller-type ray/barycentric test on the 6 finite edges.
    p,q,r=b.transpose(1,0,2)
    ba,ca=q-p,r-p
    z=np.zeros(len(b),bool)
    for j in range(3):
        s=a[:,j];d=a[:,(j+1)%3]-s
        h=np.cross(d,ca);det=mesh.m2(ba,h)
        e=s-p;k=np.cross(e,ba)
        u=mesh.m2(e,h)/det;v=mesh.m2(d,k)/det;t=mesh.m2(ca,k)/det
        z|=(u>0)&(v>0)&(u+v<1)&(t>0)&(t<1)
    return z
def plain(a,b,dev=True):
    xp=cp if dev else np
    u=xp.asarray(a,'f8',order='C');v=xp.asarray(b,'f8',order='C')
    out=xp.empty(len(a),'i4')
    kernel(dev,2,len(a),u,v,out)
    return out.get() if dev else out
def pose_frames(angle,length,mirror=False):
    return mesh.frames(np.asarray(angle),length,np.zeros_like(angle),np.ones_like(angle),mirror)
def relative(f,g):
    w=np.linalg.inv(g[:,:,:3])
    return np.ascontiguousarray(np.concatenate([w@f[:,:,:3],w@(f[:,:,3:]-g[:,:,3:])],2))
def pure(theta):
    return pose_frames(np.array(theta).reshape(-1,3),np.ones(len(theta)))
def benchmark():
    SELF.mkdir(exist_ok=True,parents=True)
    seed=np.random.default_rng(840217)
    z=seed.normal(size=(2,262144,3,3));a,b=z
    f=plain(a,b,False);g=plain(a,b,True)
    expected=meets(a,b)|meets(b,a)
    np.testing.assert_array_equal(f,g);np.testing.assert_array_equal(f,expected)
    outcomes=dict(trials=len(f),hits=int(f.sum()))
    a=np.array([[[0,0,0],[0,1,0],[1,0,0]]]*7,'f8')
    b=a.copy();b[1]+=np.array([.2,.1,0.]);b[2]+=np.array([.6,.6,0.]);b[3]+=np.array([1.,0.,0.]);b[4,:,2]+=1.e-6;b[5,0,2]=-1.;b[6,1,2]=-1.
    np.testing.assert_array_equal(plain(a,b),[1,1,0,1,0,1,1]);np.testing.assert_array_equal(plain(a,b,False),plain(a,b))
    started=perf_counter()
    ax=axis()
    info=dict(positions=len(ax.v),build=perf_counter()-started)
    print(info,flush=True)
    test=np.zeros((9,3));test[:,0]=np.deg2rad(-np.arange(0,81,10))
    q=pure(test)
    results=[]
    for i,j,f in [(1,0,q[:,1]),(0,3,q[:,0]),(2,3,q[:,2]),(1,3,q[:,1]),(2,1,q[:,2])]:
        a=limb(i);b=ax if j==3 else limb(j)
        r=contact(a,b,f);s=contact(a,b,f,False)
        np.testing.assert_array_equal(r,s)
        print(i,j,r[:,0],b.label(r[:,2]),flush=True)
        good=r[:,2]>=0
        ra=(a.v[r[good,1]]@f[good,:,:3].transpose(0,2,1))+f[good,None,:,3]
        rb=b.v[r[good,2]]
        if len(ra):
            assert (meets(ra,rb)|meets(rb,ra)).all()
        for idx,(n,w,k) in enumerate(r):
            results.append(dict(moving=i,fixed=j,ang=-10*idx,pairs=int(n),independent=int(k>=0)))
    dump(SELF/'sample.csv',results)
    put(SELF/'check.json',dict(qa=outcomes,axial=info,special=7,cpu_gpu=len(results)))
    print(outcomes)
if __name__=='__main__':benchmark()