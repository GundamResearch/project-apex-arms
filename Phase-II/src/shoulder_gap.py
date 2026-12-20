"""CO2. Rigid closest-distance measurement. All units in metres except xyz and named mm.
Default queries use both shoulder bones as archived, no marked contact sites.
"""
from ray_joint import *
from itertools import product
from scipy.spatial import cKDTree
JG=CO/'spacing'
@lru_cache
def gap_kernel(dev):
    src=(ROOT/'src/types.h').read_text()+'\n'+(ROOT/'src/mesh_margin.h').read_text().split('ENTRY void margins')[0]+'\n'+(ROOT/'src/skeletal_bvh.h').read_text().split('ENTRY void skeletal')[0]+'\n'+(ROOT/'src/shoulder_gap.h').read_text()
    if dev:return gpu(src,['bvh_gap'])[0]
    f=cpu(src).bvh_gap;f.restype=None
    return f
def close_block(a,b,t,ceiling,dev,full=False):
    fn=gap_kernel(dev)
    xp=cp if dev else np
    t=xp.asarray(t,order='C',dtype='d')
    c=xp.asarray(ceiling,order='C',dtype='d')
    src=a.device[0] if dev else a.v
    v,box=b.device if dev else (b.v,b.b)
    n=len(t)*len(src)
    out=xp.empty((len(t),len(src),2),dtype='d')
    if dev:fn(((n+127)//128,),(128,),(src,v,box,t,c,out,np.int32(len(src)),np.int32(b.offset),np.int32(n)))
    else:fn(*(ptr(x) for x in [src,v,box,t,c,out]),ct.c_int(len(src)),ct.c_int(b.offset),ct.c_int(n))
    if full:return out.get() if dev else out
    j=xp.argmin(out[:,:,0],axis=1);z=out[xp.arange(len(t)),j]
    result=xp.stack([z[:,0],j,z[:,1]],axis=1)
    return result.get() if dev else result
@lru_cache
def trees():
    h,g=pair()
    near=np.unique(h.tr.v[h.sel].reshape(-1,3),axis=0)
    return near[::7],cKDTree(np.unique(g.tr.v.reshape(-1,3),axis=0),compact_nodes=True)
def estimates(t):
    v,tree=trees()
    x=(t[:,:,:3]@v.T).transpose(0,2,1)+t[:,None,:,3]
    return tree.query(x)[0].min(1)+1.e-8
def gap(t,a=None,b=None,ceiling=None,dev=True,chunk=128,full=False):
    h,g=pair()
    if a is None:a=h.tr
    if b is None:b=g.tr
    if ceiling is None:ceiling=estimates(t)
    ceilings=np.broadcast_to(ceiling,(len(t),))
    return np.concatenate([close_block(a,b,t[k:k+chunk],ceilings[k:k+chunk],dev,full) for k in range(0,len(t),chunk)])
def pose(d,angle0,xyz=(0,0,0),mirrored=False,global_frame=False):
    u=transform(d,320,angle0,xyz)
    O=ref()[1][0]
    if global_frame:u[:,3]+=O-u[:,:3]@O
    if mirrored:
        u[1]*=-1
        if not global_frame:u[1,3]-=2*O[1]
    return u
def panels(tilts=(20,6),angles=np.linspace(0,60,61),xyz=(0,0,0)):
    keys=list(product([0,1],tilts,angles))
    return keys,np.array([pose(d,ang,xyz,m) for m,d,ang in keys])
if __name__=='__main__':
    JG.mkdir(parents=True,exist_ok=True)
    k,t=panels((20,6,0,4,8))
    g=gap(t);assert (g[:,2]>=0).all()
    h,s=pair()
    out=pd.DataFrame(k,columns=['mirror','delta','rot'])
    out['mm']=1000*g[:,0]
    out['upper']=h.tr.ids[g[:,1].astype(int)]
    out['girdle']=s.tr.ids[g[:,2].astype(int)]
    out.to_csv(JG/'pilot.csv',index=False)
    for key,x in out.groupby(['mirror','delta']):
        i=x.mm.idxmin()
        print(key,'start,minimum,end,at',x.mm.iloc[0],x.mm.loc[i],x.mm.iloc[-1],x.rot.loc[i],flush=True)
    w=gap(t[::11],dev=False)
    print('max CPU error',np.max(abs(w[:,0]-g[::11,0])),flush=True)
