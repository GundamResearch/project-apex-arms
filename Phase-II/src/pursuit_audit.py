"""CL1. Independent replication of controller, trajectory and contact calculations."""
from pursuit_check import *
def edge():
    margin=np.array([-.150,-.00005,-.000001,-1.e-9,0.,1.e-9,.000001,.00005,.150])
    x=design(entry=1.,evade=1.,gap=margin+1.,phi=0.,prey_params={'speed':.66})
    x[:,16]=4*(x[:,0]-x[:,7])+margin
    x[:,17]=x[:,20]=0.
    menu=actions([0.])
    checked=[]
    for dev in [False,True]:
        a,p=pursuit(x,menu,device=dev,trace=True)
        for j,r in enumerate(margin):
            k=a[j,0]
            if abs(r)<=1.e-7:assert k[12]==1.
            else:assert k[0]==int(r<0.) and k[12]==0.
            valid=np.isfinite(p[j,0,:,0])
            time=p[j,0,valid,0]
            np.testing.assert_allclose(time*x[j,0],p[j,0,valid,1],atol=1.e-12,rtol=0.)
            assert not p[j,0,valid,2].any() and not k[4:8].any()
            checked.append(dict(device=dev,margin=r,hit=k[0],uncertain=k[12],witness=k[3]))
    return checked
def main_audit():
    CL.mkdir(parents=True,exist_ok=True)
    t=perf_counter()
    q=edge()
    dump(CL/'limits.csv',q)
    print('analytic edge',len(q),flush=True)
    rows=[];energy=0.;cases=0
    for i in range(12):
        h=[.125,.25,.0625,.125][i%4];lag=[.5,.75,.25,0.][i%4]
        x=design(**sector(raw_points(5,1102+i)),h=h,lag=lag,rule=(i//2)%3,law=i%3,reverse=1. if i%4==1 else 10.,slowdown=.35*(i%2))
        m=actions(angles=(0.,-18.,33.),throttle=(.68,1.))
        a,p=pursuit(x,m,device=False,trace=True)
        b,r=pursuit(x,m,device=True,trace=True)
        d=audit_kinematics(x,m,a,p)
        assert d['paths']==d['matches'] and d['error_bound']<1.e-7
        assert d['command']<1.e-7 and d['propagation']<1.e-7 and d['work']<1.e-11
        np.testing.assert_allclose(a,b,atol=1.e-8,rtol=1.e-9)
        np.testing.assert_allclose(p,r,atol=1.e-8,rtol=1.e-9)
        k=dict(suite=i,h=h,lag=lag,steering=i%3,policy=(i//2)%3,fp64=float(abs(a-b).max()),state=float(np.nanmax(abs(p-r))))
        rows.append(d|k);energy=max(energy,d['work']);cases+=d['paths']
        print('kinematic',i,d['matches'],d['propagation'],flush=True)
    dump(CL/'trajectories.csv',rows)
    u=raw_points(13,8751)
    arms=actions(angles=(0.,-7.5,7.5,-27.,27.),throttle=(1.,.56))
    sym=[];N=0;terms=0
    for h,lag,law,rule,br,change in [(.125,.5,0,1,0,100.),(.25,.75,1,0,.30,1.5),(.0625,.25,2,2,.2,1.),(.125,0.,0,1,.3,100.)]:
        x=design(**sector(u),h=h,lag=lag,law=law,rule=rule,slowdown=br,reverse=change)
        rev=x.copy();rev[:,[17,30]]*=-1.
        opposite=arms.copy();opposite[:,[0,2]]*=-1.
        a=pursuit(x,arms,device=False);b=pursuit(x,arms);mirror=pursuit(rev,opposite)
        assert np.array_equal(b,mirror)
        np.testing.assert_allclose(a,b,atol=1.e-8,rtol=1.e-8)
        np.testing.assert_array_equal(a[...,0],b[...,0])
        np.testing.assert_array_equal(a[...,12],b[...,12])
        N+=a.shape[0]*a.shape[1];terms+=a.size
        z=flags(sets(a)).sum(0)
        if lag==0.:
            assert z[-1]==0
            assert np.all(a[:,0::2]==a[:,0:1]) and np.all(a[:,1::2]==a[:,1:2])
        sym.append(dict(h=h,delay=lag,law=law,lost=int(a[...,12].sum()),exact_mirror=True,
          trials=len(x)*len(arms),delta=float(abs(a-b).max()),estimate=quadrature_bound(x,4.),max_limit=float(a[...,8:11].max())))
        print('FP64',sym[-1],flush=True)
    dump(CL/'mirror.csv',sym)
    check=dict(special=len(q),independent=cases,largest_command=max(r['command'] for r in rows),
        largest_position=max(r['propagation'] for r in rows),kinetic_energy=energy,mirrors=N,
        directions=len(arms),fp64_terms=terms,largest_error=max(r['delta'] for r in sym),
        decisions_unclear=sum(r['lost'] for r in sym),seconds=perf_counter()-t)
    put(CL/'integrity.json',check)
    print(check,flush=True)
if __name__=='__main__':main_audit()
