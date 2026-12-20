"""Forelimb lookup, pose reference and independent CPU contact evaluation."""
from io_apex import *
from traits_io import T
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from functools import lru_cache
import numpy as np
LAND=get(T/'arm_facts.json')
FIELDS=OUT/'reach'
TYPE=['basis','narrow','shift','inner']
DEF_GRID=[np.linspace(.5,2.5,21),np.linspace(.4,2.,17),np.linspace(-.4,1.6,51),np.linspace(.04,1.48,37),np.linspace(0,2.16,55)]
WINDOW=np.array([.16,.115,.15])
def field_file(name):return FIELDS/(name+'.npz')
def geom(name='basis'):
    assert name in TYPE
    pins=np.array([LAND['pins'][k] for k in ['Shoulder','Elbow','Wrist']])
    tip=np.array(LAND['claw']['1' if name=='inner' else '2']['tip'])
    dirs=np.array([LAND['axes'][k] for k in ['Shoulder','Elbow','Wrist']])
    load=np.array([1.,0.,.30 if name=='inner' else -.35])
    return np.vstack([pins[0],np.diff(np.vstack([pins,tip]),axis=0),dirs,load/np.linalg.norm(load)])
@lru_cache(maxsize=12)
def hull(name):
    a=np.array(LAND['thorax_girdle' if name=='narrow' else 'thorax']['faces'])
    # Order by visibility from a reference point outside the right chest.
    return a[np.argsort(-a@np.r_[2.53,-.68,-.67,1])]
def angles(r,res=(33,37,17),name='basis'):
    x,y,z=[np.linspace(0,1,k) for k in res]
    t=r*(.7 if name=='narrow' else 1)
    a=np.meshgrid(-40*x*t-(15 if name=='shift' else 0),45*y*t-(12 if name=='shift' else 0),25*(z-.5)*t,indexing='ij')
    return np.ascontiguousarray(np.deg2rad(np.stack([v.ravel() for v in a],axis=1)))
def pose(theta,length=1.,name='basis',full=False):
    """Independent fp64 reference using rotation matrices and explicit Jacobians."""
    theta=np.asarray(theta).reshape(-1,3)
    O,p,q,r,a,b,c,f=geom(name)
    u,v,w=[Rotation.from_rotvec(t[:,None]*ax) for ax,t in zip([a,b,c],theta.T)]
    y=u*v;z=y*w
    T=u.apply(p);U=y.apply(q);V=z.apply(r)
    J=T*length+O;K=U*length+J;D=V*length+K
    # Virtual work for an axial unit force, evaluated independently in world coordinates.
    torque=np.stack([np.abs(np.sum(np.cross(D-cen,f)*axis,axis=1)) for cen,axis in zip([O,J,K],[a,u.apply(b),y.apply(c)])],1)
    margin=1/np.maximum(1,(torque*650/np.array([360.,189.,54.])/length).max(1))
    h=hull(name)
    clear=np.ones(len(J),bool)
    for P,tol in zip([(O+J)/2,J,(J+K)/2,K,(K+D)/2,D],[.062,.057,.047,.043,.044,.022]):
        d=tol*np.sqrt(length)
        can=(P[:,1]<-d)
        # Evaluate every halfspace if none can separate in a short prefix.
        for i,j in ((0,6),(6,56),(56,len(h))):
            ids=np.flatnonzero(can if i==0 else pending)
            if len(ids)==0:break
            if i==0:pending=can.copy()
            for v in np.array_split(ids,1+len(ids)//1024):
                pos=P[v]@h[i:j,:3].T+h[None,i:j,3]
                pending[v]=np.max(pos,axis=1)<=d
        if np.any(can):can&=~pending
        clear&=can
    table=np.column_stack([D[:,0]-O[0],-D[:,1],O[2]-D[:,2],np.where(clear,margin,-margin)])
    if full:return table,dict(J=J,K=K,D=D,torque=torque,margin=margin,clear=clear)
    return table
def direct(table,points,with_id=False,patch=WINDOW):
    """Brute force over all poses relevant to each target, using a Euclidean tree."""
    G=np.asarray(points).reshape(-1,3)
    valid=np.flatnonzero(table[:,3]>0)
    if not valid.size:
        zero=np.zeros(len(G))
        return (zero,np.full(len(G),-1)) if with_id else zero
    D=table[valid]
    tree=cKDTree(D[:,:3]/patch)
    value=np.zeros(len(G));idx=np.full(len(G),-1)
    for i,k in enumerate(tree.query_ball_point(G/patch,1)):
        if not len(k):continue
        u=D[k]
        gain=(1-np.sum(((G[i]-u[:,:3])/patch)**2,axis=1))**2*u[:,3]
        j=np.argmax(gain)
        value[i]=gain[j];idx[i]=valid[k[j]]
    return (value,idx) if with_id else value
def save(name,v,grid=DEF_GRID):
    FIELDS.mkdir(exist_ok=True,parents=True)
    p=field_file(name)
    assert np.isfinite(v).all() and v.min()>=0 and v.max()<=1
    with p.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,score=np.rint(v*65535).astype('<u2'),**dict(zip('LRZBX',grid)))
    p.with_suffix('.tmp').replace(p)
@lru_cache(maxsize=4)
def load(name):
    with np.load(field_file(name)) as z:
        return [z[k] for k in 'LRZBX'],z['score'].astype('f4')/np.float32(65535)
def at(name,values):
    from scipy.ndimage import map_coordinates
    g,u=load(name)
    pts=np.asarray(values).reshape(-1,5)
    indices=np.stack([(v-q[0])/(q[-1]-q[0])*(len(q)-1) for v,q in zip(pts.T,g)])
    return map_coordinates(u,indices,mode='constant',cval=0,order=1)
if __name__=='__main__':print(geom(),pose(angles(1,(5,5,5)))[:4])