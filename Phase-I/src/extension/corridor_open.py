"""L16. Allow expansion in space unused by the 10 training path records.
The protected set is conservative on the discrete sample. No statement about other poses.
"""
from universal_shape import *
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from functools import lru_cache
from scipy.ndimage import binary_dilation,binary_erosion
import path_audit as pa
folder=RES/'corridor16c'
@lru_cache(None)
def points(part):
    z=np.concatenate([np.load(f)['crossing']for f in sorted((V/'probes').glob('*.npz'))])
    q=z[(z[:,2].astype(int)%3==PARTS.index(part))&(z[:,-1]<.065)]
    a=q[:,3:5].copy();a[q[:,2]>=3,1]*=-1
    b=q[:,-1]
    return a,b
@lru_cache(None)
def base(part):
    s,p=base_mask('S',part);full=binary_fill_holes(s);void=full&~s
    ref=np.argwhere(s)[:,::-1];ctr=ref.mean(0);coords=ref-ctr
    M=coords.T@coords;e,R=np.linalg.eigh(M);T=R@np.diag(e**-.5)
    g=gauges(profile(s,p))
    components,num=label(full)
    # Separating channel of at least one empty cell between distinct outlines.
    eligible=~full&(dist(~full)<=6)
    if num>1:
        dd=[dist(components!=j)for j in range(1,num+1)]
        eligible&=abs(dd[0]-dd[1])>1.5
    space=(np.argwhere(eligible)[:,::-1]-ctr)*p
    extent=np.zeros(s.shape)
    off=np.array([[1,1],[-1,1],[1,-1],[-1,-1]])*p/2
    extent[eligible]=np.maximum((space@gauges([coords*p])[0].T).max(1),((space[:,None,:]+off)@g[0].T).max((1,2)))
    xy,depth=points(part)
    gap=np.zeros(s.shape)
    allowed=np.full(len(space),np.inf)
    bins=np.ceil(np.maximum(0,-depth)/.001)
    for t in np.unique(bins):
        d=cKDTree(xy[bins==t]).query(space)[0]
        allowed=np.minimum(allowed,d-.001*t-np.linalg.norm(p)/2)
    gap[eligible]=allowed
    return s,p,ctr,T,eligible,extent,gap,g
def attempt(part,rho,clear,budget=65):
    s,p,centre,T,eligible,extent,gap,g=base(part)
    full=binary_fill_holes(s);inside=full&~s
    add=(extent<rho)&eligible&(gap>clear)
    remove=s&(dist(~inside)<=6)&(dist(full)>=4.5)
    Y,X=np.where(add|remove);n=len(X);idx={(j,i):k for k,(j,i)in enumerate(zip(Y,X))}
    if not n:return None
    move=np.where(add[Y,X],1.,-1.)
    xy=np.c_[X,Y]-centre;r,t=(xy@T).T
    matrix=[];lo=[];hi=[]
    def con(x,low=-np.inf,high=np.inf,tau=0.):
        matrix.append(np.r_[x,tau]);lo.append(low);hi.append(high)
    for u in [np.ones(n),X-round(centre[0]),Y-round(centre[1])]:con(u*move,0.,0.)
    for d in [r*r,t*t]:
        for sign in [-1,1]:con((d+sign*r*t)*move,0.,np.inf,-1.)
    # Every altered cell must connect to unaltered cells of the selected phase.
    for mask,target in [(add,full),(remove,inside)]:
        D=dist(~target)
        for y,x in np.argwhere(mask):
            q=np.zeros(n);q[idx[y,x]]=1.;linked=False
            for a,b in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)]:
                if not(0<=a<s.shape[0]and 0<=b<s.shape[1]):continue
                if target[a,b]:linked=True;break
                if mask[a,b]and D[a,b]<D[y,x]:q[idx[a,b]]=-1.
            if not linked:con(q,high=0.)
    # A retained inner-wall cell needs a surviving path back to its shell.
    dist_inner=dist(~inside);thick=dist(full)
    for y,x in np.argwhere(remove):
        others=[(a,b)for a,b in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)]if s[a,b]and thick[a,b]<thick[y,x]]
        if not others or any(not remove[a,b]for a,b in others):continue
        q=np.zeros(n);q[idx[y,x]]=-1.
        for a,b in others:q[idx[a,b]]=1.
        con(q,high=len(others)-1)
    # Eliminate unsupported spurs. Every new cell needs two solid neighbours.
    for y,x in np.argwhere(add):
        q=np.zeros(n);q[idx[y,x]]=2.;known=0
        for a,b in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)]:
            if not(0<=a<s.shape[0]and 0<=b<s.shape[1]):continue
            if s[a,b]:known+=1
            elif add[a,b]:q[idx[a,b]]=-1.
        con(q,high=known)
    # For any exterior cell left open, reserve a path into the permanent exterior.
    # Flood from the complement of the filled envelope of all possible additions.
    boundary=binary_fill_holes(full|add);pocket=boundary&~full
    from collections import deque
    seeds=np.argwhere(pocket & binary_dilation(~boundary));routes={tuple(t):1 for t in seeds}
    queue=deque(routes.keys())
    while queue:
        y,x=queue.popleft()
        for a,b in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)]:
            if pocket[a,b]and (a,b)not in routes:
                routes[a,b]=routes[y,x]+1;queue.append((a,b))
    assert len(routes)==np.sum(pocket)
    for (y,x),lvl in routes.items():
        if lvl==1:continue
        near=[(a,b)for a,b in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)]if (a,b)in routes and routes[a,b]<lvl]
        if any(not add[a,b]for a,b in near):continue
        q=np.zeros(n)
        for a,b in near:q[idx[a,b]]=1.
        if add[y,x]:q[idx[y,x]]=-1.
        con(q,high=len(near)-1)
    cost=np.where(add[Y,X],dist(~full)[Y,X],dist(~inside)[Y,X])
    res=milp(np.r_[.000012*cost,-1.],integrality=np.r_[np.ones(n),0],
        bounds=Bounds(np.zeros(n+1),np.ones(n+1)),constraints=LinearConstraint(csr_matrix(matrix),lo,hi),
        options=dict(mip_rel_gap=.018,node_limit=budget))
    if res.x is None:return None
    out=s.copy();out[Y,X]^=res.x[:n]>.5
    if label(out)[1]!=label(s)[1]or label(binary_fill_holes(out)&~out)[1]!=label(inside)[1]:return None
    if not np.array_equal(binary_fill_holes(out),full|(out&~s)):return None
    assert out.sum()==s.sum() and np.array_equal(np.argwhere(s).sum(0),np.argwhere(out).sum(0))
    z=stress(out,p,g);count=int((out&~s).sum())
    d=dict(part=part,variant='corridor',expand=z[0],centres=z[1],solid=z[2],worst=max(z[1:]),moved=count,
       eligible=int(add.sum()),clearance_mm=clear*1000,rho=rho,budget=budget,mm_wall=(dist(binary_fill_holes(out))[binary_fill_holes(out)&~out].min()-np.sqrt(2))*5.)
    return d,out
def run():
    folder.mkdir(exist_ok=True);records=[];arrays={};tic=time.perf_counter()
    for margin,rho in itertools.product([.012,.008,.020,.016],[1.11,1.14,1.18,1.08]):
        for part in PARTS[:2]:
            z=attempt(part,rho,margin)
            if z is None:print('X',margin,rho,part,flush=True);continue
            d,a=z;d['index']=len(records)
            arrays['p%d'%len(records)]=a;records.append(d)
            print(len(records),part,margin,rho,d['moved'],d['worst'],round(time.perf_counter()-tic,2),flush=True)
            table(folder/'search.csv',records);np.savez_compressed(folder/'masks.npz',**arrays)
    checkpoint('L16_exterior',n=len(records),sha=sha(folder/'search.csv'))
if __name__=='__main__':run()