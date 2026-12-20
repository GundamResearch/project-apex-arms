"""Joint-preserving shaft changes. Local x anterior y left z upward, metres."""
from joint_gap import *
from dataclasses import dataclass
from scipy.ndimage import label
from pathlib import Path
from time import perf_counter
from itertools import product
from io_apex import readcsv
SHAPEGRID=(81,81,41)
COUNT=int(np.prod(SHAPEGRID))
TRIADS=OUTBV/'triad'
def direction(k):
    if not k:return SHIFT0
    d=readcsv(CLEARANCE/'angles.csv')[k]
    return np.array([float(d[j]) for j in 'xyz'])
@dataclass(frozen=True)
class Build:
    L:float=1.
    gap:int=18
    rule:str='both'
    orientation:int=0
    @property
    def key(self):return f'{self.rule}_{int(round(self.L*100)):03d}_g{int(self.gap):02d}_o{self.orientation:02d}'
    @property
    def lengths(self):
        a,b,c=np.linalg.norm(geom()[1:4],axis=1)
        d=(a+b+c)*(self.L-1)
        if self.rule=='both':s,t=1+d/(a+b),1+d/(a+b)
        elif self.rule=='upper':s,t=1+d/a,1.
        elif self.rule=='lower':s,t=1.,1+d/b
        else:raise KeyError(self.rule)
        assert min(s,t)>.5
        return np.array([s,t,1.])
    @property
    def delta(self):return direction(self.orientation)*self.gap*.001
    def bone(self,j,v):
        if j==2:return np.asarray(v)
        O,p,q=geom()[:3]
        origin=O if j==0 else O+p
        step=p if j==0 else q
        t=np.clip(2*((v-origin)@step/(step@step)-.25),0.,1.)
        return v+(self.lengths[j]-1.)*t[...,None]*step
    def com(self):
        return np.stack([self.bone(j,body.P0[12+j]) for j in range(3)])
    def mass(self,kg=None,growth=True):
        a=body.BASE[12:15]
        return a*(1 if kg is None else kg/a.sum())*(self.lengths if growth else 1)
@lru_cache(maxsize=8)
def tissue(j,build):
    if j==2 or build.lengths[j]==1:return limb(j)
    v,f,c,g=arm.bones()[j]
    return Tree(build.bone(j,v)[f],g,c[f[:,0]])
def forward(build,angle):
    """Return arm map, joint origins, actual axes and mass positions."""
    O,p,q,d,u,v,w,_=geom()
    angle=np.asarray(angle).reshape(-1,3)
    A,B,C=[Rotation.from_rotvec(x[:,None]*y) for x,y in zip(angle.T,[u,v,w])]
    m=A*B
    a,b,_=build.lengths
    J=O+A.apply(a*p)
    root=J+m.apply(build.delta)
    K=root+m.apply(b*q)
    arm_r=np.stack([A.as_matrix(),m.as_matrix(),(m*C).as_matrix()],axis=1)
    shoulder=np.broadcast_to(O,J.shape)
    source=np.array([O,O+p,O+p+q])
    offset=np.stack([shoulder,root,K],axis=1)-np.einsum('ijkl,jl->ijk',arm_r,source)
    tr=np.ascontiguousarray(np.concatenate([arm_r,offset[...,None]],axis=3))
    joints=np.stack([shoulder,J,K],axis=1)
    axes=np.stack([np.broadcast_to(u,J.shape),A.apply(v),m.apply(w)],axis=1)
    centers=np.einsum('ijkl,jl->ijk',arm_r,build.com())+offset
    return tr,joints,axes,centers
def populate(build,angle):
    tr,joints,axes,centers=forward(build,angle)
    n=len(tr)
    a=np.zeros((n,3,3),'d')
    for j in range(3):
        a[:,j,j:]=np.cross(axes[:,j,None,:],centers[:,j:,:]-joints[:,j,None,:])[:,:,2]*G0
    vec=np.ascontiguousarray(np.c_[(joints[:,1:]-joints[:,0:1]).reshape(-1,6),
                        tr[:,2,:,:3].reshape(-1,9),axes.reshape(-1,9)])
    # The kinematic chain must reproduce the original coordinates when the spacers are removed.
    return tr,vec,a
@lru_cache
def box_kernel():
    src=(ROOT/'src/types.h').read_text()+'\n'+(ROOT/'src/mesh_margin.h').read_text().split('ENTRY void margins')[0]+'\n'
    src+='''ENTRY void boxes(const R *bvh,const R *frame,const R *xyz,int m,int depth,R *out,int N){
    LOOP(N){
        const R *f=frame+i*12;
        Point s={1.e5,1.e5,1.e5},t={-1.e5,-1.e5,-1.e5};
        for(int j=0;j<m;++j){
           Point a=coord(f,xyz+3*j);
           s.x=low(s.x,a.x);s.y=low(s.y,a.y);s.z=low(s.z,a.z);
           t.x=high(t.x,a.x);t.y=high(t.y,a.y);t.z=high(t.z,a.z);
        }
        out[4*i+0]=s.x;out[4*i+1]=t.y;out[4*i+2]=s.y;out[4*i+3]=0.;
        int stack[32],k=0;stack[k++]=1;
        while(k){
            int j=stack[--k];const R *v=bvh+6*j;
            if(v[0]>t.x+1.e-8||v[1]>t.y+1.e-8||v[2]>t.z+1.e-8||
               v[3]<s.x-1.e-8||v[4]<s.y-1.e-8||v[5]<s.z-1.e-8)continue;
            if(j>=depth){out[4*i+3]=1.;break;}
            stack[k++]=2*j;stack[k++]=2*j+1;
        }
    }
    }'''
    return gpu(src,['boxes'])[0]
@lru_cache
def outer(j,b):
    v=b.bone(j,arm.bones()[j][0])
    return cp.asarray(v[ConvexHull(v).vertices])
def staged(b,j,f,mirror=False):
    fb=f.copy()
    if mirror:fb[:,1,:]*=-1.
    points=outer(j,b)
    out=cp.empty((len(fb),4),'f8')
    k=box_kernel();ax=axis()
    k(((len(fb)+127)//128,),(128,),(ax.device[1],cp.asarray(fb),points,np.int32(len(points)),
            np.int32(ax.offset),out,np.int32(len(fb))))
    a=out.get()
    # Referenced hind limb bounding boxes end before x=0.52 m in this frame.
    assert a[:,0].min()>.52,(b,a[:,0].min())
    flags=np.zeros(len(fb),int)
    ids=np.flatnonzero(a[:,3])
    if len(ids):flags[ids]=contact(tissue(j,b),ax,fb[ids])[:,0]
    margin=a[:,2] if mirror else -a[:,1]
    return flags,margin,len(ids)
def clearset(name,b,controls=True):
    angle=geometry(name)[1]
    tr,vec,g=populate(b,angle)
    if b.L==1. and not b.gap:
        p0=pose_frames(angle,np.ones(len(angle)))
        np.testing.assert_allclose(p0,tr,atol=1.e-13,rtol=1.e-13)
    n=SHAPEGRID
    tr0=tr.reshape(*n,3,3,4)
    poses=[tr0[:,0,20,0],tr0[:,:,20,1].reshape(-1,3,4),tr[:,2]]
    masks={};meta=dict(name=name,key=b.key,phases=len(angle),lengths=b.lengths.tolist(),gap=b.delta.tolist())
    for j,f in enumerate(poses):
        for mirrored in (False,True):
            k=f'{j}'+('left' if mirrored else 'right')
            z,m,stage=staged(b,j,f,mirrored)
            dim=[(n[0],1,1),(n[0],n[1],1),n][j]
            masks[k]=((z==0)&(m>.002)).reshape(dim)
            meta[k]=dict(n=len(f),narrow=stage,intersect=int((z>0).sum()),side=int((m<=.002).sum()))
    for j,i,w,k in [(1,0,tr0[0,:,20],'elbow'),(2,1,tr0[0,0,:],'wrist'),(2,0,tr0[0].reshape(-1,3,3,4),'independent')]:
        z=contact(tissue(j,b),tissue(i,b),relative(w[:,j],w[:,i]))[:,0]
        s=(1,81,1) if j==1 else ((1,1,41) if i==1 else (1,81,41))
        masks[k]=(z==0).reshape(s)
        meta[k]=dict(n=len(z),intersect=int((z>0).sum()),min=int(z.min()),max=int(z.max()))
    free=np.ones(SHAPEGRID,bool)
    for key,v in masks.items():
        free&=v
    c,nodes=label(free)
    # Shifted start represents a separate orientation. Do not connect between the two grids.
    core=free&(c==c[0,0,20]) if c[0,0,20]!=0 else np.zeros_like(free)
    meta.update(static=int(free.sum()),connected=int(core.sum()),components=int(nodes))
    if controls:
        rng=np.random.default_rng(221865)
        pick=rng.integers(0,len(tr),80)
        if core.any():pick=np.r_[pick,rng.choice(np.flatnonzero(core),size=80)]
        hand_ok=np.ones(len(pick),bool)
        for j in range(3):
            a=tissue(j,b)
            h=tr[pick,j].copy()
            for i in (0,1):
                if i:h[:,1,:]*=-1
                hand_ok&=contact(a,axis(),h,False)[:,0]==0
                v=outer(j,b).get()@h[:,1,:3].T+h[:,1,3]
                hand_ok&=(v.min(0)>.002 if i else v.max(0)<-.002)
            for k in range(j):
                rot=relative(tr[pick,j],tr[pick,k])
                hand_ok&=contact(a,tissue(k,b),rot,False)[:,0]==0
        np.testing.assert_array_equal(free.ravel()[pick],hand_ok)
        meta['checked']=len(pick)
    return free.ravel(),core.ravel(),meta,masks
def settings():
    a=[Build(L) for L in LARRAY]
    a+=[Build(1.,g) for g in (0,17,22,32)]
    a+=[Build(L,18,k) for L,k in product([1.25,1.5],['upper','lower'])]
    a+=[Build(1.,18,'both',i) for i in [1,4,6,8,10,12]]
    return a
def store_clear(name,b):
    dst=TRIADS/'allowed'
    dst.mkdir(exist_ok=True,parents=True)
    f=dst/(name+'_'+b.key+'.npz')
    rec=f.with_suffix('.json')
    if rec.exists() and f.exists():
        r=get(rec);assert sha(f)==r['sha']
        return r
    t=perf_counter()
    free,core,m,masks=clearset(name,b)
    np.savez_compressed(f,free=free,core=core,**masks)
    m.update(sha=sha(f),seconds=perf_counter()-t)
    put(rec,m)
    return m
def allowed(name,b):
    dst=TRIADS/'allowed'
    f=dst/(name+'_'+b.key+'.npz')
    assert sha(f)==get(f.with_suffix('.json'))['sha']
    with np.load(f) as d:return d['free'],d['core']
def panel_clear():
    t=perf_counter();rows=[]
    with Meter(.5) as u:
        for name,b in product(['basis','shift'],settings()):
            u.active=b.key+'_'+name
            x=store_clear(name,b)
            print(name,b.key,x['static'],x['connected'],x['2right']['narrow'],round(x['seconds'],2),round(perf_counter()-t,2),flush=True)
            rows.append({k:x[k] for k in ['name','key','static','connected','components','checked','seconds']}|
                {k:x[k]['intersect'] for k in ['0left','1left','2left','0right','1right','2right','elbow','wrist','independent']})
            if u.records:dump(TRIADS/('monitor_'+u.stamp.replace(':','-')+'.csv'),u.records)
    dump(TRIADS/'gates.csv',rows)
    put(TRIADS/'builds.json',dict(model=model(),stats=u.stats(),builds=[vars(b) for b in settings()]))
if __name__=='__main__':panel_clear()