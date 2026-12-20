"""W15. Keep exterior and centroid invariant, optimize material distribution inside by MILP.
No muscle trajectories enter the objective or constraints. The empty regions are variables.
"""
from universal_shape import *
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
V=RES/'inset15'
def solve(part,shell=4,node_limit=240,penalty=0.002):
    s,p=base_mask('S',part);full=binary_fill_holes(s);void=full&~s
    units,nc=label(full)
    xy=np.argwhere(s)[:,::-1];centre=xy.mean(0)
    c=xy-centre
    cov=c.T@c
    ev,R=np.linalg.eigh(cov)
    T=R@np.diag(1/np.sqrt(ev))
    # Move or reshape voids only in a core at fixed distance from exterior.
    core=full & ((dist(full)>=shell)|void)
    Y,X=core.nonzero();n=len(X);assert n
    u=np.c_[X,Y];cols=(u-centre)@T
    U=np.r_[np.ones((1,n)),u.T-np.rint(centre)[:,None]]
    # Unknowns are void membership, and a lower bound on whitened gain.
    b=void[core].astype(float)
    r=cols[:,0];t=cols[:,1];A=np.array([r*r,t*t,r*t])
    z=A@b
    objective=np.zeros(n+1);objective[n]=-1.
    # Discourage excess perimeter via a small interaction-free displacement cost.
    objective[:n]=penalty*(np.where(b>0,-dist(void)[core],dist(~void)[core]))/n
    constraints=[];upper=[];lower=[]
    def add(u,L,H,v=0.):
        constraints.append(np.r_[u,v]);lower.append(L);upper.append(H)
    for a in U:add(a,a@b,a@b)
    # Optimize a rigorous lower bound on both normalized principal moments via Gershgorin.
    for k in range(2):
        for sign in (-1,1):
            a=A[k]+sign*A[2];add(a,-np.inf,a@b,1.)
    # Star-shaped growth on digital paths toward an original interior pixel.
    for j in range(nc):
        mask=(units==j+1)&void
        if not mask.any():continue
        vy,vx=np.where(mask)
        iy=np.argmin((vy-vy.mean())**2+(vx-vx.mean())**2)
        seed=(int(vy[iy]),int(vx[iy]))
        cells=(units==j+1)&core
        route={seed:0};keys={(y,x):k for k,(y,x)in enumerate(zip(Y,X))if cells[y,x]}
        import collections
        queue=collections.deque([seed])
        while queue:
            a,d=queue.popleft()
            for w in [(a+1,d),(a-1,d),(a,d+1),(a,d-1)]:
                if w not in route and w in keys:route[w]=route[a,d]+1;queue.append(w)
        for (y,x),k in keys.items():
            h=np.zeros(n);h[k]=1.
            if (y,x)==seed:add(h,1.,1.);continue
            if (y,x)not in route:add(h,0.,0.);continue
            for w in [(y+1,x),(y-1,x),(y,x+1),(y,x-1)]:
                if w in route and route[w]<route[y,x]:h[keys[w]]=-1.
            add(h,-np.inf,0.)
    res=milp(objective,integrality=np.r_[np.ones(n),0],bounds=Bounds(np.zeros(n+1),np.ones(n+1)),
        constraints=LinearConstraint(csr_matrix(np.array(constraints)),lower,upper),
        options=dict(mip_rel_gap=.02,node_limit=node_limit))
    if res.x is None:return None
    out=full.copy();out[core]=res.x[:-1]<.5
    assert np.array_equal(full,binary_fill_holes(out))and out.sum()==s.sum()
    assert np.array_equal(np.argwhere(out).sum(0),np.argwhere(s).sum(0))
    if label(out)[1]!=label(s)[1]or label(full&~out)[1]!=label(void)[1]:return None
    z=stress(out,p,gauges(profile(s,p)))
    d=dict(part=part,variant='inset',expand=z[0],centres=z[1],solid=z[2],worst=max(z[1:]),moved=int((out&~s).sum()),
           min_mm=float((np.min(dist(full)[full&~out])-np.sqrt(2))*5),mm_before=float((np.min(dist(full)[void])-np.sqrt(2))*5),
           cavities=label(void)[1],parts=nc,pixels=int(out.sum()),pitch=.005,shell=shell,nodes=int(res.mip_node_count),
           norm_gain=float(res.x[-1]),gap=float(res.mip_gap),objective=float(-res.fun),penalty=penalty)
    return d,out
def explore():
    import time
    t=time.perf_counter();V.mkdir(parents=True,exist_ok=True)
    logs=[];arrays={}
    for shell,penalty in [(4.5,.002),(4,.002),(5,.002),(5.5,.002),(4.5,.02),(4.,.02),(5.,.02),(5.5,.02)]:
        for part in PARTS[:2]:
            sol=solve(part,shell,300,penalty)
            if sol is None:
                print('NO',part,shell,penalty,flush=True);continue
            d,o=sol;d['index']=len(logs)
            arrays['v%d'%len(logs)]=o;logs.append(d)
            print(part,shell,penalty,d['moved'],d['worst'],d['min_mm'],d['gap'],round(time.perf_counter()-t,2),flush=True)
            table(V/'search.csv',logs);np.savez_compressed(V/'designs.npz',**arrays)
if __name__=='__main__':explore()