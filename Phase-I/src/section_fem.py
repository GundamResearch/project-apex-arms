"""Independent 2D Q4 Saint-Venant warping solve and normal stress integrated over pixels.
Linear prismatic cross-section, free warping, homogeneous isotropic material. No cranial FE claim.
Units m / N / Pa. Cross-section #0,1,2 refers to femur, shank, metatarsus.
"""
from allocation import *
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
FEM=RES/'fem'
def warping(mask,pitch,refine=1):
    """Unit twist, G=1. Minimize integral |grad(w)+(-y,x)|² over a raster cross-section.
    One nodal value per disconnected domain fixes the additive constant.
    The sub-elements NEVER change the actual boundary of the raster.
    """
    dx,dy=np.broadcast_to(np.array(pitch,float),(2,))/refine
    a=np.repeat(np.repeat(mask,refine,0),refine,1) if refine>1 else mask
    y,x=np.where(a);cent=np.c_[(x-x.mean())*dx,(y-y.mean())*dy]
    ne=len(x)
    L,hole_count=label(a)
    stride=a.shape[1]+1
    base=y*stride+x+L[y,x]*stride*(a.shape[0]+1)
    ids,node=np.unique((base[:,None]+np.array([0,1,stride+1,stride])).ravel(),return_inverse=True)
    node=node.reshape(ne,4)
    nn=len(ids);ax=np.array([-1.,1.,1.,-1.]);ay=np.array([-1.,-1.,1.,1.])
    coords=[];D=[];wgt=dx*dy/4
    for p,q in itertools.product([-1/np.sqrt(3),1/np.sqrt(3)],repeat=2):
        coords.append(cent+np.array([.5*dx*p,.5*dy*q]))
        D.append(np.stack([ax*(1+q*ay)/2/dx,ay*(1+p*ax)/2/dy]))
    D=np.array(D)
    pts=np.stack(coords,axis=1)
    G=np.stack([-pts[:,:,1],pts[:,:,0]],axis=-1)
    local=(D.transpose(0,2,1)@D).sum(0)*wgt
    row=np.repeat(node,4,1);col=np.tile(node,(1,4))
    matrix=coo_matrix((np.tile(local.ravel(),ne),(row.ravel(),col.ravel())),shape=(nn,nn)).tocsr()
    rhs=-np.einsum('eai,aij->ej',G,D)*wgt
    f=np.bincount(node.ravel(),weights=rhs.ravel(),minlength=nn)
    ncom,comp=connected_components(matrix,directed=False)
    fixed=np.unique(comp,return_index=True)[1];free=np.ones(nn,bool);free[fixed]=False
    w=np.zeros(nn)
    w[free]=spsolve(matrix[free][:,free],f[free])
    resid=np.linalg.norm(matrix@w-f)/max(1.e-18,np.linalg.norm(f))
    flux=np.einsum('aik,ek->eai',D,w[node])+G
    J=(flux*flux).sum()*wgt;tau=(G*flux).sum()*wgt
    assert J>0 and abs(tau/J-1)<1e-7 and resid<1e-7
    XY=pts.reshape(-1,2)
    B=np.c_[np.ones(len(XY)),XY[:,1],-XY[:,0]]
    coeff=np.linalg.solve((B.T@B)*wgt,B.T).T
    q=np.sqrt((flux**2).sum(axis=-1)).ravel()/J
    balance=np.max(abs(wgt*B.T@coeff-np.eye(3)))
    r=dict(elements=ne,nodes=nn,domains=ncom,area=ne*dx*dy,J=J,Ipolar=(G*G).sum()*wgt,
           weak_residual=resid,torque_residual=abs(tau/J-1.),nb_balance=balance,
           max_unit_tau=q.max(),q95_unit_tau=np.percentile(q,95))
    return r,XY,np.c_[coeff,q]
@lru_cache(None)
def gpukernel():
    import cupy as cp
    return cp.RawKernel((ROOT/'src/section_fem.cu').read_text('utf8'),'section_g',options=('--std=c++17',))
def gpu_vm(loads,phi):
    import cupy as cp
    a=cp.asarray(np.ascontiguousarray(loads,dtype='f8'))
    p=cp.asarray(np.ascontiguousarray(phi,dtype='f8'))
    out=cp.empty(len(loads),dtype='f8')
    gpukernel()((len(loads),),(256,),(a,p,out,np.int32(len(loads)),np.int32(len(phi))))
    return out.get()
def vm_points(v,phi):
    sig=v[...,:3]@phi[:,:3].T
    shear=v[...,3,None]*phi[:,3]
    return np.hypot(sig,np.sqrt(3.)*shear)
def normal_bounds(mask,pitch,L):
    # Rectangular moments are integrated exactly. Beam stress at vertices bounds the
    # normal component everywhere inside each pixel under the stated linear assumption.
    dx,dy=np.broadcast_to(pitch,(2,));y,x=np.where(mask)
    xy=np.c_[(x-x.mean())*dx,(y-y.mean())*dy]
    B=np.c_[np.ones(len(xy)),xy[:,1],-xy[:,0]]
    M=B.T@B+len(xy)*np.diag([0.,dy*dy/12,dx*dx/12])
    corners=np.concatenate([xy+np.array([sx*dx,sy*dy]) for sx,sy in itertools.product([-.5,.5],repeat=2)])
    corners=corners[ConvexHull(corners).vertices]
    C=np.c_[np.ones(len(corners)),corners[:,1],-corners[:,0]]
    basis=np.linalg.solve(M*dx*dy,C.T)
    return np.max(abs(L[:,:3]@basis),axis=1)
def benchmarks():
    FEM.mkdir(exist_ok=True)
    rows=[]
    for r2 in (0.,.6):
        for n in (16,32,64,96,160):
            y,x=np.mgrid[:n,:n]
            r=np.hypot(y-(n-1)*.5,x-(n-1)*.5)*2./n
            a=(r<1)&(r>=r2)
            rec,_,_=warping(a,2./n)
            exact=np.pi/2*(1.-r2**4)
            rows.append(dict(kind='circle' if r2==0 else 'annulus',diameter_cells=n,analytical=exact,abs_relative=abs(rec['J']/exact-1),**rec))
    table(FEM/'exact.csv',rows)
    print('J at 160 px',[(r['kind'],r['abs_relative']) for r in rows if r['diameter_cells']==160],flush=True)
    assert max(r['abs_relative'] for r in rows if r['diameter_cells']==160)<.035
@lru_cache(2)
def wrench(code):
    z=np.load(RES/f'axes/{code}_wrenches.npz')
    a=z['raw'];names=list(z['names']);out=[];err=[]
    for i,b in enumerate(BONES):
        q=a[:,names.index(b)]
        S=matq(GS.find("JOINT[@ID='"+b+"']").get('StressOrientation'))
        RR=Rotation.from_quat(q[:,:4],scalar_first=True).as_matrix()@S
        F=q[:,4:7];T=q[:,7:10]-np.cross(q[:,10:13],F)
        comps=np.concatenate([np.einsum('nji,nj->ni',RR,v) for v in [F,T]],1)
        pts=sosfilt(butter(2,5.,fs=10000,output='sos'),comps,axis=0)
        err.append(abs(pts[:,2:5]-loadset('local',code,'all')[i]).max())
        out.append(pts)
    print('max local projection difference',max(err),flush=True);assert max(err)<1.e-4
    return out
def cases():
    D=readj(FD/'plans.json')['designs']
    return {'Stan':('control',np.ones((3,2))),
      'dual_exchange':('control',np.array(readj(OUT/'selection.json')['cases']['dual_exchange']['scale_xy'])),
      'wide_box':('wide_box',np.ones((3,2))),
      **{n:(D[n]['name'],np.repeat(np.sqrt(D[n]['area'])[:,None],2,1)) for n in ('hybrid_120','wide_box_120','wide_box_124')}}

def direct_cases():
    plans=readj(FD/'plans.json')['designs']
    for tag in ['wide_box_120_local_combined','wide_box_120_local_moved','femur_120_local_combined']:
        plan=plans[tag.split('_local_')[0]]
        p=RES/'captured'/tag
        zz=np.load(p/'loads.npz')
        assert list(zz['names'])==BONES
        yield tag,plan['name'],np.repeat(np.sqrt(np.array(plan['area']))[:,None],2,axis=1),zz['filtered']
    if (RES/'showcase.json').is_file():
        for code,x in readj(RES/'showcase.json').items():
            zz=np.load(RES/'captured'/x['load']/'loads.npz')
            assert list(zz['names'])==BONES
            yield x['load'],x['pattern'],np.repeat(np.sqrt(np.array(x['area']))[:,None],2,axis=1),zz['filtered']
def solve():
    t=time.perf_counter()
    r=[];fields={};model_rows=[];stats=[];tests={}
    dt=1.e-4
    data=list(direct_cases())
    cases_all=[(key,pat,d,wrench('4')) for key,(pat,d) in cases().items()]+data
    with Meter('fem',.1) as mon:
        for name,pattern,coeff,load in cases_all:
            mon.stage='FE_'+name
            # Compare beam-centre peaks with an independently retained local replay.
            if name in [a[0] for a in data]:
                check=readj(RES/'captured'/name/'check.json')['peak_MPa']
            elif name=='dual_exchange':
                check=next(float(v['peak_MPa']) for v in readtab(OUT/'peaks.csv') if v['tag']==name and v['window']=='all' and v['mode']=='local' and v['code']=='4')
            elif name in ('Stan','wide_box'):
                check=next(float(v['peak']) for v in readtab(RD/'direct.csv') if v['name']==('control' if name=='Stan' else name) and v['window']=='all' and v['mode']=='local' and v['code']=='4')
            else:
                check=next(float(v['peak']) for v in readtab(FD/'comparisons.csv') if v['tag']==name and v['mode']=='local' and v['code']=='4')
            run=[]
            for j,((mask,dx),arr) in enumerate(zip(get_masks(pattern),load)):
                L=np.ascontiguousarray(arr[:,2:6])
                pitch=dx*coeff[j%3]
                rec,xy,phi=warping(mask,pitch)
                v=gpu_vm(L,phi)*1.e-6
                peak=int(v.argmax());ids=np.unique(np.r_[0,peak,len(L)-1,np.linspace(0,len(L)-1,11).astype(int)])
                cpus=vm_points(L[ids],phi).max(1)*1.e-6
                residual=abs(v[ids]-cpus).max()
                assert residual<1e-7
                estimate=vm_points(L[peak],phi)*1.e-6
                edge=normal_bounds(mask,pitch,L)*1.e-6
                points,_=describe(mask,dx)
                center=np.abs(independent_section(points*coeff[j%3],np.prod(pitch),L[:,:3])).max(1)*1.e-6
                a0=max(abs(L[:,3]))
                row=dict(case=name,shaft=BONES[j],steps=len(L),center_MPa=center.max(),edge_MPa=edge.max(),
                     peak_torque_Nm=a0,max_tau_MPa=rec['max_unit_tau']*a0*1e-6,q95_tau_MPa=rec['q95_unit_tau']*a0*1e-6,
                     vm_peak_MPa=v[peak],vm_time_s=(peak+1)*dt,vm_area95_at_peak_MPa=np.percentile(estimate,95),
                     cpu_max_error_MPa=residual,shear_average_upper_MPa=(np.linalg.norm(arr[:,:2],axis=1)/rec['area']).max()*1.e-6,**rec)
                run.append(row);r.append(row)
                # Save fields at each shaft's own maximum equivalent-stress instant.
                fields[name+'_'+str(j)]=np.c_[xy,estimate,L[peak,:3]@phi[:,:3].T*1.e-6,abs(L[peak,3])*phi[:,3]*1.e-6]
                if name in ['Stan','wide_box_120_local_combined','femur_120_local_combined'] or 'limit100_local' in name:
                    for m in [1,2,3]:
                        info,_,ht=warping(mask,pitch,m)
                        # Re-evaluate the equivalent-stress peak over all instants on refined meshes too.
                        vs=v if m==1 else gpu_vm(L,ht)*1.e-6
                        stats.append(dict(case=name,shaft=BONES[j],subdiv=m,equivalent_MPa=vs.max(),
                              area95_at_peak=np.percentile(vm_points(L[vs.argmax()],ht),95)*1.e-6,**info))
                if name in ['Stan','wide_box_120_local_combined','femur_120_local_combined','wide_box_120'] or 'limit100_local' in name:
                    # Every tenth sample is retained as a plot aid, not used to locate maxima.
                    fields[name+'_series_'+str(j)]=np.c_[center[::10],edge[::10],v[::10],L[::10,3]]
            h0=max(v['center_MPa'] for v in run);diff=abs(h0-check)
            assert diff<.00001,(name,check,h0)
            h1=max(v['edge_MPa'] for v in run)
            limiting=max(run,key=lambda r:r['vm_peak_MPa'])
            model_rows.append(dict(case=name,check_MPa=check,center=h0,edge=h1,peak_VM=limiting['vm_peak_MPa'],
                       limiting=limiting['shaft'],time_s=limiting['vm_time_s'],VM95=limiting['vm_area95_at_peak_MPa'],match_error=diff))
            print(name,round(h0,3),round(h1,3),round(limiting['vm_peak_MPa'],3),limiting['shaft'],flush=True)
            table(FEM/'summary.csv',model_rows);table(FEM/'sections.csv',r);table(FEM/'mesh_refinement.csv',stats)
    np.savez_compressed(FEM/'fields.npz',**fields)
    extra=sum(int(a['subdiv']>1) for a in stats)
    info=dict(solves=len(r)+extra,element_count=sum(a['elements'] for a in r)+sum(a['elements'] for a in stats if a['subdiv']>1),
           replay_cases=len(cases_all),wall_s=time.perf_counter()-t,core_gpu_point_pairs=sum(4*x['elements']*x['steps'] for x in r),
           max_torque_equilibrium=max(v['torque_residual'] for v in r+stats),max_FE_residual=max(v['weak_residual'] for v in r+stats),
           cpu_error_MPa=max(v['cpu_max_error_MPa'] for v in r),beam_error_MPa=max(v['match_error'] for v in model_rows))
    writej(FEM/'validation.json',info);checkpoint('torsion',**info);print(info)
if __name__=='__main__':
    benchmarks();solve()
