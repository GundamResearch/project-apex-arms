"""Physical-space constraints, shape and hull sensitivities. Lengths in mm."""
from family22 import *
from scipy.optimize import minimize
from scipy.special import logsumexp

def training_path(j):
    return OUT/f'22_{REGIONS[j].title()}_witness.npz'
def export_training():
    sys.path.insert(0,str(ROOT/'src'/'extension'))
    import smooth17
    for j,region in REGIONS.items():
        wt=smooth17.witnesses(region.title())
        path=training_path(j)
        if path.exists():assert np.array_equal(np.load(path)['w'],wt)
        else:np.savez_compressed(path,w=wt)
        print('training points',region,len(wt),sha(path))
@lru_cache(None)
def obs(j,step=0.):
    w=np.load(training_path(j))['w']
    if step>0:
        _,idx=np.unique(np.round(w/step),axis=0,return_index=True)
        w=w[idx]
    return w[:,0]+1j*w[:,1]
@lru_cache(None)
def envelope(j,ref='native'):
    if ref=='native':z=np.concatenate([a[0]for a in outlines('S',j)])
    else:z=boundary(read21('S',j,float(ref)))[0]
    p=ConvexHull(xy(z)).equations
    return -p[:,:2]/p[:,2,None]
def point_polygon(p,z):
    """Signed distance from each of m points to a counterclockwise polygon.
    Index, fraction and outward normal of a closest segment. Negative inside.
    For optimization only. Refined validation uses a separate winding check.
    """
    e=np.roll(z,-1)-z
    x=p[:,None]-z
    a=np.clip(dot(e,x)/abs(e)**2,0.,1.)
    delta=x-a*e
    dist2=delta.real**2+delta.imag**2
    k=np.argmin(dist2,axis=1);j=np.arange(len(k))
    r=delta[j,k];d=abs(r)
    n=-1j*e[k]/abs(e[k])
    d*=np.where(dot(n,r)<0.,-1.,1.)
    act=abs(d)>1e-12
    n[act]=r[act]/d[act]
    return d,k,a[j,k],n
def gapmin(p,z,Dz,Dp=None,sharp=6.):
    d,k,t,n=point_polygon(p,z)
    val,w=smaller(d,sharp)
    normal=n*w
    grad=-dot(normal[:,None],(1.-t[:,None])*Dz[k]+t[:,None]*Dz[(k+1)%len(z)]).sum(0)
    if Dp is not None:grad+=dot(normal[:,None],Dp).sum(0)
    return val,grad,d.min()
def smaller(x,s):
    a=x.min()
    v=np.exp(-s*(x-a));s0=v.sum()
    return a-math.log(s0)/s,v/s0
def gauge_height(p,dp,E):
    v,k=hullvalues(p,E)
    g=np.einsum('ni,nij->nj',E[k],dp)
    return v,g
def score22(a,H):
    # Exact equivalent load multiplier per point. A common rho is found
    # during optimization by introducing rho as an epigraph variable.
    return ratio_fast(a['B'],H)
def curve22(F,a):
    w=a['d'];dd=a['dd'];z=a['Dz']
    D=F.D
    d=D@z.real+1j*(D@z.imag)
    e=D@d.real+1j*(D@d.imag)
    v=abs(w)
    k=cross(w,dd)/v**3
    g=(cross(d,dd[:,None])+cross(w[:,None],e))/v[:,None]**3-3*(k/v**2)[:,None]*dot(w[:,None],d)
    return k,g
class Challenge:
    def __init__(self,F,sigmas=(5.,),n0=96,guard=5.6,wall=16.,sep=5.8,extent=1.195,step=3.,radius=10.,H=None):
        self.F=F
        self.W=obs(F.j,step)
        self.H=target(F.j,tuple(sigmas),n0)if H is None else H
        self.Hxy=envelope(F.j)
        self.guard=guard;self.wall=wall;self.sep=sep;self.extent=extent;self.radius=radius
        self.at=None;self.calls=0
    def physical(self,a):
        F=self.F;z,Dz=a['z'],a['Dz']
        con=[]
        def row(key,val,grad,measure,norm):
            con.append((key,float(val)/norm,np.asarray(grad)/norm,float(measure)))
        k,G=curve22(F,a)
        s,w=smaller(-abs(k),420.)
        if self.radius:
            row('radius',s+1./self.radius,-(w*np.sign(k))@G,1./abs(k).max(),.05)
        outer=z[F.exts]
        H=self.Hxy
        val,idx=hullvalues(xy(outer),H)
        s,w=smaller(-val,620.)
        row('extent',self.extent+s,-dot((H[idx,0]+1j*H[idx,1])[:,None],Dz[F.exts]).T@w,val.max(),.18)
        s,w=smaller(a['R'],4.)
        row('min_radial',s-5.,w@a['DR'],a['R'].min(),20.)
        for h,(o,i)in enumerate(F.slices):
            g,Dg,value=gapmin(self.W,z[o],Dz[o])
            row(f'guard{h}',g-self.guard,Dg,value,16.)
            # Hole nodes must stay inside their own outer contour by wall mm.
            p=z[i];delta,idx,t,n=point_polygon(p,z[o])
            val,w=smaller(-delta,4.)
            b=Dz[o]
            Dq=b[idx]*(1-t[:,None])+t[:,None]*b[(idx+1)%len(b)]
            dg=dot((n*w)[:,None],Dq-Dz[i]).sum(0)
            row(f'wall{h}',val-self.wall,dg,-delta.max(),16.)
        if len(F.slices)>1:
            o,m=[q[0]for q in F.slices]
            for i,(s,r)in enumerate([(o,m),(m,o)]):
                d,g,val=gapmin(z[r],z[s],Dz[s],Dz[r])
                row(f'separate{i}',d-self.sep,g,val,16.)
        return con
    def constraints(self,y):
        F=self.F;self.calls+=1
        rho=y[-1];x=y[:-1]*F.norm
        a=F.evaluate(x)
        # Test (p/rho, s²/rho²) inside every upper facet and projected wall.
        u=np.array([1./rho,1./rho,1./(rho*rho)])
        val,idx=hullvalues(a['B']*u,self.H)
        dy=-(self.H[idx]*a['B'])@(u*np.array([1.,1.,2.])/rho)
        grad=np.einsum('ni,nij->nj',self.H[idx]*u,a['DB'])
        phys=self.physical(a)
        constraints=np.r_[1.-val,[r[1]for r in phys]]
        J=np.zeros((len(constraints),len(y)))
        J[:len(val),:-1]=-grad*F.norm
        J[:len(val),-1]=-dy
        J[len(val):,:-1]=np.stack([r[2]for r in phys])*F.norm
        self.at=y.copy();self.ans=constraints,J;self.last=phys;self.a=a
        return self.ans
    def request(self,y,j):
        if self.at is None or not np.array_equal(self.at,y):self.constraints(y)
        return self.ans[j]
    def start(self,x):
        F=self.F;a=F.evaluate(x)
        rho=score22(a,self.H)[0]
        return np.r_[x/F.norm,min(2.,rho+.02)]
    def run(self,x,limit=150,tol=2.e-8,reg=3e-6,verbose=False):
        F=self.F
        t0=time.perf_counter()
        init=self.start(x)
        def obj(y):
            return y[-1]+reg*(y[:-1]@y[:-1]),np.r_[2*reg*y[:-1],1.]
        path=[]
        def tick(y):
            v=self.request(y,0)
            item=dict(step=len(path),evals=self.calls,rho=y[-1],feasible=float(v.min()),**{k:q for k,_,_,q in self.last})
            for i,h in enumerate(y[:-1]*F.norm):item['x%02d'%i]=h
            path.append(item)
            if verbose and len(path)%10==1:print(len(path),self.calls,round(y[-1],6),round(v.min(),6),
                {k:round(q,2)for k,_,_,q in self.last},flush=True)
        tick(init)
        result=minimize(obj,init,jac=True,method='SLSQP',bounds=list(zip(np.r_[F.low/F.norm,.45],np.r_[F.high/F.norm,3.])),
            constraints=[dict(type='ineq',fun=lambda y:self.request(y,0),jac=lambda y:self.request(y,1))],
            callback=tick,options=dict(maxiter=limit,ftol=tol,disp=False))
        tick(result.x)
        design=result.x[:-1]*F.norm
        rho=score22(self.a,self.H)[0]
        info=dict(steps=len(path),calls=self.calls,elapsed=time.perf_counter()-t0,success=bool(result.success),
                    message=str(result.message),rho=rho,x=design,margin=path[-1]['feasible'],physical={k:q for k,_,_,q in self.last})
        return info,path
def testconstraint(j):
    f=Fouriers(j)
    rng=np.random.default_rng(47981)
    P=Challenge(f)
    y=P.start(f.initial()+rng.normal(size=f.m)*.11)
    dy=rng.normal(size=len(y));dy/=np.linalg.norm(dy)
    h=1.e-5
    c,J=P.constraints(y)
    e=P.constraints(y+h*dy)[0]-P.constraints(y-h*dy)[0]
    print(j,'max. derivative discrepancy',abs(e/(2*h)-J@dy).max(),
           [(k,round(u,3))for k,u in zip([z[0]for z in P.last],(e/(2*h)-J@dy)[f.N:])])
if __name__=='__main__':
    if '--export'in sys.argv:export_training()
    for j in REGIONS:
        testconstraint(j)
        F=Fouriers(j);P=Challenge(F)
        info,path=P.run(F.initial(),125,verbose=True)
        djson(f'22_pilot{j}.json',info);csvout(f'22_pilot{j}.csv',path)
        print('Done',j,{k:v for k,v in info.items()if k!='x'},flush=True)
