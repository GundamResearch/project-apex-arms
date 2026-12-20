"""Independent CPU, CUDA and analytic checks for the projected dental screen."""
from bite_space import *
from moments import real,source,cpu,gpu,cp,ptr,ct
from scipy.stats import qmc
def constants():
    vals=dict(JAW_X=Q[0,0],JAW_Y=Q[0,1],JAW_L1=D0,JAW_L2=D1,JAW_0=R0,JAW_1=R1)
    for j,v in enumerate(TEETH[SETS[3]]):
        vals.update({f'APEX{j}_X':v[0],f'APEX{j}_Y':v[1]})
    return ''.join('#define '+k+' '+real(z)+'\n' for k,z in vals.items())
def native(x):
    s=source(('jaw.h','test_jaw.h'),False,constants())
    m=cpu(s)
    k,=gpu(s,['neck_test'])
    a=np.empty_like(x);b=cp.empty_like(cp.asarray(x))
    m.neck_test.restype=None
    m.neck_test(ptr(x),ptr(a),ct.c_int(len(x)))
    k(((len(x)+127)//128,),(128,),(cp.asarray(x),b,np.int32(len(x))))
    y=b.get()
    np.testing.assert_array_equal(a[:,0:2],y[:,0:2])
    assert np.max(abs(y-a))<1.e-11
    return a,float(np.max(abs(y-a)))
def run():
    BP.mkdir(exist_ok=True,parents=True)
    v=envelope();v.to_csv(BP/'bounds.csv',index=False)
    base=np.ascontiguousarray(qmc.Sobol(4,seed=778123).random_base2(15)*[2.28,1.10,.475,.54]+[.36,-.25,.79,.74])
    ref=base.copy();ref[:,2:4]=1.
    rows=[];probes=[]
    pr=np.r_[base,ref]
    dense_sets=[np.union1d(SETS[3],SETS[15]),np.union1d(np.union1d(SETS[3],SETS[15]),SETS[31])]
    stacked=np.concatenate([np.c_[pr,np.full(len(pr),j+1)] for j in range(3)])
    out,err=native(stacked)
    for mode,bend in enumerate(BENDS):
        hit=out[len(pr)*mode:len(pr)*(mode+1)]
        x,y,nl,h=pr.T
        valid,solution=solve(x,y,nl,h,bend,SETS[3],np.linspace(-bend[1],bend[1],11))
        np.testing.assert_array_equal(valid,hit[:,0]>0)
        a=hit[valid,1:].copy()
        a[:,0]=SETS[3][a[:,0].astype(int)]
        np.testing.assert_allclose(solution[valid],a,atol=2.e-12)
        delta=np.max(abs(forward(a,nl[valid],h[valid])-np.c_[x,-y][valid]))
        assert delta<1.e-12
        sel=np.linalg.norm(np.c_[ref[:,0],-ref[:,1]]-Q[0],axis=1)
        low=limits(bend)
        impossible=(sel<low['rmin']-1.e-12)|(sel>low['rmax']+1.e-12)
        assert not np.any(valid[len(base):]&impossible)
        probes.append(dict(level=mode+1,n=len(pr),success=int(sum(valid)),reference=len(ref),base_pass=int(sum(valid[len(base):])),
                          excluded_by_radius=int(impossible.sum()),residue=delta,cuda_err=err))
        for isref in [False,True]:
            p=ref if isref else base
            sample=p[:4096]
            c=valid[(len(base) if isref else 0):][:4096]
            keep=c.copy()
            for q,r in zip(dense_sets,[21,41]):
                u,w=solve(*sample.T,bend,q,np.linspace(-bend[1],bend[1],r))
                assert np.all(u>=keep)
                keep=u
                rows.append(dict(level=mode+1,ref=int(isref),tests=len(c),teeth=len(q),angles=r,base=int(c.sum()),
                        denser=int(u.sum()),misses=int((u&~c).sum()),spurious=int((c&~u).sum())))
    pd.DataFrame(probes).to_csv(BP/'audit.csv',index=False)
    pd.DataFrame(rows).to_csv(BP/'density.csv',index=False)
    print(probes);print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':run()
