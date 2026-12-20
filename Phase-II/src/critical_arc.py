"""Reconstruct the candidate shoulder contact edge along the near-critical arc."""
from threshold_sites import *
from size_scout import merits
def samples(d,q,l,az):
    # independent binary64 proposal at a fixed angular perturbation
    v,yy=ts.init()[:2]
    h=np.deg2rad(.1);z=np.deg2rad(az)
    a=command(d,q,np.rad2deg(np.arctan2(np.sin(h)*np.cos(z),np.cos(h))),np.rad2deg(np.arcsin(np.sin(h)*np.sin(z))))
    r=(3*l/(4*np.pi*950*.49))**(1./3.)
    gap=-r/np.hypot(1,.7*np.tan(np.deg2rad(2)))-yy-v[1]
    B=v[1]-(a@v)*a[:,1];C=np.cross(a,v)[:,1]
    t=2*np.arctan(gap/(C+np.sqrt(C*C-(2*B+gap)*gap)))
    return a,Rotation.from_rotvec(t[:,None]*a).as_matrix()
def arc():
    d=np.linspace(16,19.9,391);q=307.10+(19.9-d)*3.42
    def assess(z):
        a,K=samples(d,z,30,218+(d-18)*3.5)
        c=x[fa[2937]]@K.transpose(0,2,1)*1000+np.array(MOVE)
        b=np.broadcast_to(y[fb[23783]],c.shape)
        diff,wa,wb=be.closest(c,b,True)
        return np.linalg.norm(diff,axis=1)/1.e6-10,wa,wb
    for j in range(6):
        g=assess(q)[0]
        q-=np.clip(g/(assess(q+.0001)[0]-g)*.0001,-.7,.7)
    g,wa,wb=assess(q)
    a,K=samples(d,q,47.004842,38+(d-18)*5.)
    stress=merits(a,30,47.004842,withjoint=False)
    A=np.column_stack([d,q,g,stress[:,0],stress[:,1]-.17])
    print(A[::30].round(6))
    print('top',A[A[::,4].argmax()])
    def ws(w):
        r=np.maximum(0,np.rint(w*1.e8)).astype('i8')
        r[np.arange(len(r)),r.argmax(1)]+=10**8-r.sum(1)
        return r
    pairs=np.column_stack([np.full(len(q),2937),np.full(len(q),23783),ws(wa),ws(wb)])
    put(ts.OUT0/'arc.json',dict(proposals=A.tolist(),sites=pairs.tolist()))
if __name__=='__main__':arc()
