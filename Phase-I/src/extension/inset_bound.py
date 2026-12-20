"""An outer bound on any reallocation inside the unchanged digital silhouette.
Solve the continuous relaxation to find a dual witness. A separate integer script
evaluates that witness for every admissible distribution, with no solver trust.
"""
from universal_shape import *
from scipy.optimize import linprog
def witness(part):
    s,p=base_mask('S',part);full=binary_fill_holes(s)
    x=np.argwhere(s)[:,::-1].astype(float);g=x.mean(0);f=np.argwhere(full)[:,::-1].astype(float)
    f=f-g;x=x-g;cov=x.T@x;n=len(x)
    angles=np.pi*np.arange(180)/180
    e=np.c_[np.cos(angles),np.sin(angles)]
    den=np.einsum('ia,ab,ib->i',e,cov,e)
    e/=np.sqrt(den[:,None])
    coefficients=(e@f.T)**2
    eq=np.c_[np.ones(len(f)),f].T
    res=linprog(np.r_[np.zeros(len(f)),-1.],A_ub=np.c_[-coefficients,np.ones(len(e))],b_ub=np.zeros(len(e)),
        A_eq=np.c_[eq,np.zeros(3)],b_eq=[n,0.,0.],bounds=(0.,None) if False else [(0.,1.)]*len(f)+[(0.,None)],method='highs')
    assert res.success
    # Positive weights on directions define a PSD matrix. Round in integer coordinates.
    Q=-(e.T*res.ineqlin.marginals)@e
    assert np.linalg.eigvalsh(Q)[0]>1.e-10
    v=res.eqlin.marginals[1:]
    cost=(f@Q*f).sum(1)
    cand=[]
    for sign in [-1,1]:
        z=cost+sign*f@v
        obj=np.sort(z)[-n:].sum()
        cand.append((obj,sign))
    obj,sign=min(cand);scale=10**15
    assert abs(obj+res.fun)<1.e-5,(obj,res.fun)
    q=np.array([Q[0,0],Q[0,1],Q[1,1],sign*v[0],sign*v[1]])
    z=dict(part=part,material=n,interior=len(f),weights=[int(round(j*scale))for j in q],relaxation=float(-res.fun),bound=float(obj))
    return z
if __name__=='__main__':
    d=RES/'inset15';d.mkdir(exist_ok=True)
    results={}
    for part in PARTS[:2]:
        z=witness(part);print(z,flush=True);results[part]=z
    writej(d/'dual.json',results);checkpoint('W15_dual',sha=sha(d/'dual.json'))