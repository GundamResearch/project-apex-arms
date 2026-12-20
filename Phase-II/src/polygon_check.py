"""Independent HiGHS bracket by inscribed and circumscribed polygonal cones."""
from capacity_score import *
from contact_panel import limits
from scipy.optimize import linprog
import warnings
from scipy.optimize import OptimizeWarning
def polygon_program(pos,norm,cap,mu,direction,k=32,restriction=None):
    # Force components are solved directly in world coordinates, unlike the conic solve.
    m=len(norm);n=m*3+1
    v=np.zeros((6,n));v[:,-1]=direction
    t=np.arange(k)*2*np.pi/k
    w=np.zeros((m*(k+1),n));rhs=np.zeros(len(w))
    rhs[:m]=cap
    cross=np.zeros_like(w)
    for j,(a,p) in enumerate(zip(norm,pos)):
        # Distinct from the local tangent orientation in basis().
        ref=np.eye(3)[np.argsort(abs(a))[1]]
        b=np.cross(a,ref);b/=np.linalg.norm(b);c=np.cross(a,b)
        sl=slice(3*j,3*j+3);q=slice(m+j*k,m+j*k+k)
        y=np.cross(p,np.eye(3)).T
        v[:3,sl]=np.eye(3);v[3:,sl]=y
        w[j,sl]=a
        w[q,sl]=np.outer(np.cos(t),b)+np.outer(np.sin(t),c)
        cross[q,sl]=mu*a
    if restriction is not None:
        # Direct torque·force inequalities in world coordinates.
        jac,limit=restriction
        aux=np.zeros((6,n));aux[:3,-7:-4]=jac[0];aux[3:,-4:-1]=jac[1]
        w=np.r_[w,aux,-aux];cross=np.r_[cross,np.zeros((12,n))]
        rhs=np.r_[rhs,np.tile(limit,4)]
    cost=np.zeros(n);cost[-1]=-1.
    result=[];error=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        for bound in (np.cos(np.pi/k),1.):
            z=linprog(cost,A_ub=w-cross*bound,b_ub=rhs,A_eq=v,b_eq=np.zeros(6),
                bounds=(None,None),method='highs',options=dict(threads=1,primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9))
            if not z.success:raise ArithmeticError(z.message)
            result.append(-z.fun);error.append(max(abs(v@z.x).max(),np.max((w-cross*bound)@z.x-rhs)))
    return np.array(result),max(error)
def check_one(x,j,k=32,mu=1.,key='axial',num=3):
    G,c=sc.load_case(x,j,num)
    bounds=limits(G,x['joint'][j],x['cap'][j]) if num>2 else None
    world=(x['joint'][j],x['cap'][j]) if num>2 else None
    line=sc.DIRECTION[key]
    sol=sc.solve(G,mu,c,line,limits=bounds)
    p=sc.reflect(x['coordinates'][j,:num]);n=sc.reflect(x['inward'][j,:num])
    br,e=polygon_program(p,n,c,mu,line,k,world)
    return dict(index=j,fan=k,mu=mu,task=key,contacts=2*num,primal=sol[0],dual=sol[1],
         inner=br[0],outer=br[1],violation=max(0.,br[0]-sol[1],sol[0]-br[1]),lp_error=e,
         gap=br[1]-br[0],residual=max(sol[2:5]))
def run():
    d,x=prepare_data();y,metadata=load()
    z=np.random.Generator(np.random.Philox(8843001))
    jobs=[]
    q=labels().index('torque_1.0')
    near=np.argsort(abs(y[:,q,0]-1.))[:40]
    win=np.where(y[:,q,0]>1.)[0]
    for j in np.union1d(near,win):
        for k in [16,64,128]:jobs.append((j,k,1.,'axial',3))
    for nm,mu,num in [('axial',2.,3),('axial',2.,2),('rise',1.,3),('side',1.,3),('dive',1.,3),('reverse',1.,3)]:
        task=nm if nm!='axial' else ('teeth_2.0' if num==2 else 'torque_2.0')
        i=labels().index(task)
        ids=np.union1d(z.choice(len(y),size=48,replace=False),np.argsort(abs(y[:,i,0]-1.))[:32])
        for j in ids:jobs.append((j,32,mu,nm,num))
    out=[]
    for j,work in enumerate(jobs):
        out.append(check_one(x,*work))
    p=pd.DataFrame(out)
    print(len(p),p.violation.max(),p.lp_error.max(),p.gap.median())
    assert p.violation.max()<1.e-6 and p.lp_error.max()<1.e-6
    p.to_csv(REPLAY/'polygon.csv',index=False)
if __name__=='__main__':run()
