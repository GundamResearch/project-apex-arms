"""Where do the two signs come from? Fixed S15 loading, thighs only.
Mesh and integration-order checks. Use convex pruning for point peaks,
scan every recorded time on CPU for both whole-section quadratic forms.
"""
from time29 import *
from scipy.spatial import cKDTree
from freeze31 import fixed31
from solid29 import *
import hashlib
KEYS=['F','Mx','My','T','Vx','Vy']
def boundary():
    p,q=[fixed31(b,5)['sec'][0]for b in ('F27','X31')]
    rows=[];plot=[]
    for tag,a,b in zip(['outer','inner'],p,q):
        n=65536
        # Every continuum boundary point lies within pi times this derivative bound / n of some sample.
        ca,cb=[z.grid(n,0)[0]for z in (a,b)]
        ea,eb=[np.pi*np.sum(abs(z.c*z.k))/n for z in (a,b)]
        def near(A,B):
            x=np.stack((A.real,A.imag),1);y=np.stack((B.real,B.imag),1)
            return cKDTree(y).query(x)
        da,ia=near(ca,cb);db,ib=near(cb,ca)
        row=dict(rim=tag,samples=n,F_to_X=da.max(),X_to_F=db.max(),F_rad=ea,X_rad=eb,
                  lower_mm=max(da.max()-eb,db.max()-ea),upper_mm=max(da.max()+ea,db.max()+eb),
                  F_diameter_x=np.ptp(ca.real),F_diameter_y=np.ptp(ca.imag),
                  X_diameter_x=np.ptp(cb.real),X_diameter_y=np.ptp(cb.imag))
        print(row,flush=True);rows.append(row)
        for i in range(0,n,64):
            plot.append(dict(rim=tag,k=i,x_F=ca[i].real,y_F=ca[i].imag,x_X=cb[i].real,y_X=cb[i].imag,
                             dist_F=da[i],dist_X=db[i],nearest_x=cb[ia[i]].real,nearest_y=cb[ia[i]].imag))
    csvout('41_boundary.csv',rows);csvout('41_shape.csv',plot)
def gram(body,grid,order):
    qs=read29(body,5,grid);assert len(qs)==1
    cap=center29(qs)[0];g,w=leggauss(order)
    x,S,d=sample29(qs[0],cap,(g,g))
    W=(d*np.outer(w,w).ravel()).ravel()
    area=W.sum();assert W.min()>0 and abs(area/27490.909090909-1)<1.e-4
    V=Mises()
    def integrate(P):
        H=(S.swapaxes(1,2)@P@S).reshape(len(S),36)
        M=(W@H/area).reshape(6,6)
        M=(M+M.T)/2
        assert np.linalg.eigvalsh(M)[0]>0
        return M
    return area,{'rms':integrate(V.T@V),'energy':integrate(np.linalg.inv(elasticity()))}
def average(Y,M):
    t0=time.perf_counter();steps=[];peaks=[];chol=np.linalg.cholesky(M)
    err=0.
    for i,z in enumerate(Y):
        y=z@chol;sq=np.einsum('ij,ij->i',y,y)
        j=np.argmax(sq);peak=np.sqrt(sq[j]);steps.append(j+1);peaks.append(peak)
        check=z[j]@M@z[j];err=max(err,abs(np.sqrt(check)-peak))
        if i%43==0:
            alt=np.sum(z*(z@M),axis=1)
            err=max(err,abs(np.sqrt(alt.max())-peak))
    h,k,_=Y.shape
    return dict(peak=np.array(peaks),step=np.array(steps),site=-np.ones(h,int),pruned_hi=np.zeros(h)),dict(
       histories=h,steps=k,grid=1,direct=h*k,pruned=0,visits=h*k,cpu_fields=h,err=err,gpu_ms=0.,wall_s=time.perf_counter()-t0)
def go():
    boundary()
    f,runs=data29(33)
    q,w=batch26(f,runs,'S15','K')
    ids,W=load29(q,w,5)
    assert W.shape==(256,40000,6)
    rows=[];cost=[];mats=[]
    with Meter('41_location',.8)as meter:
        for b in ('F27','X31'):
            for g in 'def':
                meter.stage=b+'_'+g
                area,forms=gram(b,g,6)
                _,test=gram(b,g,4)
                for method,Q in forms.items():
                    err=abs(test[method]-Q)/np.sqrt(np.outer(np.diag(Q),np.diag(Q)))
                    mats.append(dict(body=b,mesh=g,kind=method,area_mm2=area,order_check=err.max(),
                         **{f'm{i}{j}':Q[i,j]for i in range(6)for j in range(i,6)}))
                z,F=fmt29(b,5,g)
                for h in (0,1):
                    Y=W.copy()
                    if not h:Y[:,:,4:]=0.
                    for name,M in [('point',None),*forms.items()]:
                        if M is None:
                            stats,c=temporal(Y,F,200,True)
                        else:stats,c=average(Y,M)
                        data=dict(body=b,mesh=g,kind=name,alpha=h)
                        cost.append(dict(**data,**c))
                        for idx,(r,k)in enumerate(ids):
                            step=stats['step'][idx];site=stats['site'][idx]
                            line=dict(**data,case=r['case'],law=r['law'],shaft=k,step=step,peak=stats['peak'][idx],
                                site=site,x=z[site].real if site>=0 else '',y=z[site].imag if site>=0 else '',
                                pruned_hi=stats['pruned_hi'][idx],load_sha=r['load_sha'])
                            for key in ('xx','yy','zz','xy','yz','xz'):line[key]=stats[key][idx]if key in stats else ''
                            line.update(dict(zip(KEYS,Y[idx,step-1])))
                            rows.append(line)
                    del Y
                print(b,g,len(rows),flush=True)
                csvout('41_peaks.csv',rows);csvout('41_cost.csv',cost);csvout('41_forms.csv',mats)
if __name__=='__main__':go()
