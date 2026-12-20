from threshold_upper import TESTS,meshdata,MOVE
import threshold_scout as ts
from io_apex import *
import numpy as np
import bone_envelope as be

from size_scout import command
from scipy.spatial.transform import Rotation
v,yy=ts.init()[:2]
x,fa,y,fb=be.side(meshdata(),True)
def path(d,q,l):
    d,q,l=map(float,(d,q,l));z=np.arange(3600)*np.pi/1800
    h=np.deg2rad(.1)
    p=np.sin(h)*np.cos(z)
    a=command(d,q,np.rad2deg(np.arctan2(p,np.cos(h))),np.rad2deg(np.arcsin(np.sin(h)*np.sin(z))))
    r=(3*l/(4*np.pi*950*.49))**(1./3.)
    gap=-r/np.hypot(1,.7*np.tan(np.deg2rad(2)))-yy-v[1]
    B=v[1]-(a@v)*a[:,1];C=np.cross(a,v)[:,1]
    t=2*np.arctan(gap/(C+np.sqrt(C*C-(2*B+gap)*gap)))
    K=Rotation.from_rotvec(t[:,None]*a).as_matrix()
    return K,z,t
tree=be.Divide(y[fb])
def gather(d,q,l,azimuth):
    K,z,t=path(d,q,l)
    c=x[fa]@K[round(azimuth*10)].T*1000+np.array(MOVE)
    u,v,_=tree.candidates(c,10500000)
    dist=be.closest(c[u],y[fb[v]])
    good=np.argsort(np.linalg.norm(dist,axis=1))[:4]
    best=20;pair=None
    for i,j in zip(u[good],v[good]):
        c=x[fa[i]]@K.transpose(0,2,1)*1000+np.array(MOVE)
        b=np.broadcast_to(y[fb[j]],c.shape)
        ds,wa,wb=be.closest(c,b,True)
        dx=np.linalg.norm(ds,axis=1)/1.e6
        k=dx.argmin()
        if dx[k]<best:
            best=dx[k]
            def w(wt):
                zz=np.maximum(0,np.rint(wt*1.e8)).astype('i8')
                zz[zz.argmax()]+=10**8-zz.sum()
                return list(zz.tolist())
            pair=[int(i),int(j),*w(wa[k]),*w(wb[k])]
            pos=k*.1
    return float(best),pos,pair
def new_sites(r):
    i=r['inputs']
    v=[]
    for j,start in enumerate([30,i[8]-1,i[9]-1,i[10]-1]):
        a,b,c=gather(i[j],i[j+4],start,r['direction'][j][-1])
        print(j+1,round(a,7),round(b,2),c,flush=True)
        v.append(c)
    return v
def run():
    d=ts.init()
    additions=[]
    z=ts.solve()
    def updated():
        e=np.array(additions,'i8')
        u=(x[fa[e[:,0]]].astype('d')*e[:,2:5,None]).sum(1)/1.e14
        w=(y[fb[e[:,1]]].astype('d')*e[:,5:8,None]).sum(1)/1.e17-np.array(MOVE)/1.e9
        return (*d[:5],np.vstack((d[-2],u)),np.vstack((d[-1],w)))
    for k in range(4):
        additions+=new_sites(z)
        ts.init=updated
        z=ts.solve(np.array(z['inputs']))
        print(k,np.array(z['inputs']).round(7),flush=True)
    rows=[]
    for t in (0,.02,.01,.005,.002,.001,.0005):
        p=ts.solve(np.array(z['inputs']),reserve=np.array([1.,0.,.25])*t)
        print(t,np.array(p['inputs']).round(8),flush=True)
        rows.append(p)
    put(ts.OUT0/'augmented.json',dict(pairs=additions,proposals=rows))
if __name__=='__main__':run()
