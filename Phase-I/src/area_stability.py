"""Peak in time of an area statistic; distinct from the area statistic at a pointwise maximum.
Bound every skipped time sample by reverse triangle inequality on the stress norm. Exact over 10 kHz ticks.
"""
from section_fem import *
def percentile_peak(L,phi,stride=50):
    # Homogeneous equal-area Gauss points. Interpolate ranks as in numpy.percentile(method='linear').
    from math import ceil
    h=(len(phi)-1)*.95;i=int(h);j=ceil(h)
    def cpu(ids):
        vals=[]
        for a in range(0,len(ids),72):
            x=L[ids[a:a+72]]
            sig=x[:,:3]@phi[:,:3].T
            squared=sig*sig+((3*x[:,3:4]**2)*phi[None,:,3]**2)
            squared.partition((i,j),axis=1)
            vals.append(((1.-(h-i))*np.sqrt(squared[:,i])+(h-i)*np.sqrt(squared[:,j]))*1.e-6)
        return np.concatenate(vals)
    fixed=np.unique(np.r_[np.arange(0,len(L),stride),len(L)-1])
    p=cpu(fixed)
    z=np.arange(len(L))
    A=abs(phi).max(0)*1.e-6;A[-1]*=np.sqrt(3.)
    idx=z//stride
    def bound(ix):return p[ix]+abs(L-L[fixed[ix]])@A
    ub=np.minimum(bound(idx),bound(np.minimum(len(fixed)-1,idx+1)))
    best=p.argmax();u=p[best];t=fixed[best]
    additional=np.flatnonzero(ub>=u-1.e-10)
    additional=np.setdiff1d(additional,fixed)
    if len(additional):
        b=cpu(additional)
        assert np.max(b-ub[additional])<1.e-8
        if b.max()>u:u=b.max();t=additional[b.argmax()]
    assert abs(u-np.percentile(vm_points(L[t],phi),95)*1e-6)<1e-8
    return u,t,len(fixed)+len(additional)
def main():
    output=[];t=time.perf_counter()
    compare=[('Stan','control',np.ones((3,2)),wrench('4'))]+[r for r in direct_cases() if 'combined' in r[0] or 'limit100_local' in r[0]]
    with Meter('area_stability') as mon:
        for name,pattern,coeff,load in compare:
            mon.stage=name
            for i,((mask,dx),a) in enumerate(zip(get_masks(pattern),load)):
                L=a[:,2:6].copy()
                for m in [1,2,3]:
                    stat,X,phi=warping(mask,dx*coeff[i%3],m)
                    q,index,n=percentile_peak(L,phi)
                    output.append(dict(case=name,shaft=BONES[i],subdiv=m,max_area95_MPa=q,time_s=(index+1)*.0001,
                            sampled=n,bounded=len(L)-n,grid=len(L),gauss=len(phi),J=stat['J']))
                table(FEM/'area95.csv',output)
                print(name,BONES[i],np.round([r['max_area95_MPa'] for r in output[-3:]],3),flush=True)
    d=[]
    for name,_,_,_ in compare:
        val=np.array([max(r['max_area95_MPa'] for r in output if r['case']==name and r['subdiv']==m) for m in [1,2,3]])
        d.append(dict(case=name,mesh1=val[0],mesh2=val[1],mesh3=val[2],rel_delta23=val[2]/val[1]-1))
    table(FEM/'area95_summary.csv',d)
    checkpoint('area95',seconds=time.perf_counter()-t,n=len(output),summary=d)
if __name__=='__main__':main()
