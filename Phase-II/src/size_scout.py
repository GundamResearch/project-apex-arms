"""Rank candidate families. All values in this file are heuristic proposals."""
from axis_confusion import *
from scipy.spatial.transform import Rotation
from steer_arm import basis,turnvector
def command(d,q,x,y):
    u,v,w=basis()
    a=np.deg2rad(d+x)[...,None];r=np.deg2rad(q)[...,None];b=np.deg2rad(y)[...,None]
    t=np.cos(r)*v+np.sin(r)*w
    return (u*np.cos(a)+t*np.sin(a))*np.cos(b)+np.cross(u,t)*np.sin(b)
@lru_cache
def needed():
    p=Pair(squeeze='1.025')
    v=fl(p.a)+points()[13278]/1.e6
    u,w=shortlist()
    return p,v,u/1.e17,w/1.e17-np.array(MOVE)/1.e9
def merits(a,lo,hi,ratio=1.025,withjoint=True):
    p,v,u,w=needed()
    def angle(mass):
        b=v[1]-(a@v)*a[:,1]
        c=np.cross(a,v)[:,1]
        r=(mass*3/(4*np.pi*950*.49))**(1/3)
        h=-r/(1+(.7*np.tan(np.deg2rad(2)))**2)**.5-float(p.o[1])-v[1]
        return 2*np.arctan(h/(c+np.sqrt(np.maximum(0,c*c-(2*b+h)*h))))
    t1=angle(lo);t2=angle(hi)
    M=Rotation.from_rotvec(t2[:,None]*a).as_matrix()
    G=np.cross(fl(p.e),fl(p.b)+points()[13278]/1.e6)
    rate=M@G
    torque=rate@np.array([0.,float(p.y)*ratio/1.025,float(p.z)])+(M@fl(p.tissue))[:,2]
    K=Rotation.from_rotvec(t1[:,None]*a).as_matrix()
    if withjoint:
        closest=[]
        for j in range(0,len(K),100):
            D=u@K[j:j+100].transpose(0,2,1)-w
            closest.append(np.sqrt(np.einsum('ijk,ijk->ij',D,D).min(1)))
        gap=np.concatenate(closest)*1000
    else:gap=np.full(len(t1),np.nan)
    return np.stack([60-np.rad2deg(t1),189-abs(torque),gap],axis=1)
def trial(d,q,h,lo,hi,ratio=1.025,withjoint=True):
    d,q=np.atleast_1d(d),np.atleast_1d(q)
    t=np.deg2rad(np.arange(0,360,30));a=command(d[:,None],q[:,None],h*np.cos(t),h*np.sin(t))
    return merits(a.reshape(-1,3),lo,hi,ratio,withjoint).reshape(len(d),-1,3).min(1)
def scan(d0,d1,q0,q1,h,l,u,spacing=10,rd=.1,rq=1,ratio=1.025,n=6):
    d,q=np.mgrid[d0:d1+rd/10:rd,q0:q1+rq/10:rq].reshape(2,-1)
    k=(d<=20-h+1.e-9)
    d,q=d[k],q[k]
    a=trial(d,q,h,l,u,ratio,False)
    keep=np.all(a[:,:2]>0,1)
    if not keep.any():return np.empty((0,6))
    d,q=d[keep],q[keep]
    a=trial(d,q,h,l,u,ratio)
    score=np.min((a-[0,0,spacing])*[.5,1,2.5],1)
    k=np.argsort(-score)[:n]
    return np.column_stack([d[k],q[k],a[k],score[k]])
def trial2(lo,hi,n=6):
    d,q=np.mgrid[4.5:19.91:.1,285:368:1].reshape(2,-1)
    a=trial(d,q,.1,lo,hi,1.025,False)
    rank=np.min(a[:,:2]*[.8,1.],axis=1)
    k=np.argsort(-rank)[:160]
    d,q=d[k],q[k]
    a=trial(d,q,.1,lo,hi)
    rank=np.min((a-[0,0,10])*[.8,1.,3],axis=1)
    k=np.argsort(-rank)[:n]
    return np.column_stack([d[k],q[k],a[k],rank[k]])
if __name__=='__main__':
    for l,u in [(30,45),(30,47),(40,55),(42,57),(43,58),(52,66),(54,68),(55,69),(64,77),(68,80)]:
        print(l,u,trial2(l,u,2).round(3),flush=True)
