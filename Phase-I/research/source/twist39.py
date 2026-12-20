"""Series 39. Test torsion by intervention, time extension and reference sensitivity."""
from extra34 import *
from solid29 import Mises
def run():
    folder,meta=fe.data29(33)
    rows=[];cost=[];checks=[];t0=time.perf_counter()
    with Meter('39_twist',.8)as meter:
        for b in ('F27','X31'):
            sec={j:fe.fmt29(b,j,'d')for j in (5,3)}
            for j in (5,3):
                z,F=sec[j]
                H=Mises()@F
                # reflection-even response: normal and XY; odd response: YZ and XZ
                fmax=np.linalg.norm(H,axis=1).max(0)
                leak_even=np.linalg.norm(H[:,:3,3:],axis=1).max(0)/fmax[3:]
                leak_odd=np.linalg.norm(H[:,3:,:3],axis=1).max(0)/fmax[:3]
                checks.append(dict(body=b,region=REGIONS[j],stations=len(z),Tmax=fmax[3],
                    mirror_even=max(leak_even),mirror_odd=max(leak_odd)))
            for batch in range(1,17,4):
                v=[r for r in meta if r['body']==b and batch<=r['block']<batch+4]
                assert len(v)==32 and all(q['converged']and q['two_seconds']for q in v)
                a,w=batch26(folder,v,b,'K')
                assert a==v
                for window in (2,10):
                    if window==10:
                        full={q['case']for q in v if all(r['comparable']for r in v if r['case']==q['case'])}
                        a=[q for q in v if q['case']in full]
                        w=[np.load(mt.cache33()/(r['trial']+'.npy'),mmap_mode='r')for r in a]
                        assert all(hashlib.sha256(memoryview(x)).hexdigest()==r['filtered_sha']for r,x in zip(a,w))
                    if not a:continue
                    for j in (5,3):
                        z,F=sec[j];ids,X=fe.load29(a,w,j)
                        Vmax=np.sqrt(X[:,:,4]**2+X[:,:,5]**2).max(axis=1)
                        for twist,alpha in ([(0,0),(0,1),(-1,1)]if window==2 else [(1,0),(1,1)]):
                            meter.stage=f'{b}_{j}_{batch}_{window}_{twist}_{alpha}'
                            Y=X.copy();Y[:,:,3]*=twist;Y[:,:,4:]*=alpha
                            out,t=fe.temporal(Y,F,200,True)
                            info=dict(body=b,window=window,region=REGIONS[j],twist=twist,alpha=alpha)
                            H=Mises()@F[out['site']]
                            loads=X[np.arange(len(X)),out['step']-1]
                            u=(H[:,:,:3]@loads[:,:3,None]).squeeze(2)
                            m=H[:,:,3]*loads[:,3:4]
                            s=(H[:,:,4:]@loads[:,4:,None]).squeeze(2)
                            assert np.max(abs(np.linalg.norm(u+twist*m+alpha*s,axis=1)-out['peak']))<1.e-7
                            for i,(r,k)in enumerate(ids):
                                h={field:data[i]for field,data in out.items()}
                                q=z[h['site']]
                                rows.append(dict(**info,case=r['case'],block=r['block'],law=r['law'],shaft=k,x=q.real,y_canonical=q.imag,**h,
                                    Vmax=Vmax[i],axial_bending=u[i]@u[i],torsion=m[i]@m[i],transverse=s[i]@s[i],twist_V=2*m[i]@s[i],
                                    residual_T=2*u[i]@m[i],residual_V=2*u[i]@s[i],load_sha=r['load_sha']))
                            t['cells']=t.pop('grid');cost.append(dict(**info,start=batch,**t))
                            del Y
                        del X
                print(b,batch,len(rows),round(time.perf_counter()-t0,2),flush=True)
                csvout('39_peaks.csv',rows);csvout('39_cost.csv',cost)
            csvout('39_mirror.csv',checks)
    print('fully processed',len(rows),'visits',sum(q['visits']for q in cost),checks)
if __name__=='__main__':run()
