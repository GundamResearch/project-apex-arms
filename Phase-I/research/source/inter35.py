"""Disentangle superposed load contributions on the identical d mesh.
Off-unit alpha is a controlled algebraic diagnostic, not replayed dynamics.
"""
from time29 import *
from statistics import median
import check_forces as ck
import math,sys
def trial35(study):
    folder,runs=data29(study)
    label='35_'+str(study)
    rows=[];costs=[];t0=time.perf_counter()
    with Meter(label,.76)as meter:
        for source in ['F27','X31','Z31','S15','G31']:
            v,w=batch26(folder,runs,source,'K')
            assert len(v)==(64 if study==31 else 128)
            own=np.arange(-1.,2.01,.25).tolist() if study==31 and source in ('F27','X31')else[-1.,0.,1.]
            targets={source:own}
            if source in ('F27','X31','S15'):
                for b in ('F27','X31'):
                    if b!=source:targets[b]=[0.,1.]
            for j in (5,3):
                ids,U=load29(v,w,j)
                for b,scales in targets.items():
                    z,F=fmt29(b,j,'d')
                    X=U.copy()
                    for alpha in scales:
                        meter.stage=source+'_'+b+'_'+str(j)+'_'+str(alpha)
                        X[:,:,4:]=U[:,:,4:]*alpha
                        out,cost=temporal(X,F,200,True)
                        metadata=dict(study=study,source=source,body=b,region=REGIONS[j],alpha=alpha)
                        sites=out['site'];action=U[np.arange(len(ids)),out['step']-1]
                        part1=F[sites,:,:4]@action[:,:4,None];part2=F[sites,:,4:]@action[:,4:,None]
                        u=(Mises()@part1).squeeze(-1);v2=(Mises()@part2).squeeze(-1)
                        a=np.sum(u*u,1);c=np.sum(v2*v2,1);d=2*np.sum(u*v2,1)
                        assert np.max(abs(out['peak']**2-(a+alpha*d+alpha*alpha*c)))<1.e-7
                        for i,(row,shaft)in enumerate(ids):
                            idx=sites[i];pos=z[idx]
                            item={k:y[i]for k,y in out.items()}
                            rows.append(dict(**metadata,case=row['case'],block=row['block'],law=row['law'],shaft=shaft,
                                x=pos.real,y_canonical=pos.imag,**item,baseline_sq=a[i],cross_term=d[i],lateral_sq=c[i],
                                **dict(zip(['F','Mx','My','T','Vx','Vy'],action[i])),load_sha=row['load_sha']))
                        costs.append(dict(**metadata,**cost))
                    print(study,source,b,j,len(rows),round(time.perf_counter()-t0,2),flush=True)
                del X,U
            del w
            csvout(label+'_peaks.csv',rows);csvout(label+'_cost.csv',costs)
    print(study,'history count',len(rows),'visits',sum(r['visits']for r in costs))
if __name__=='__main__':trial35(int(sys.argv[1]))
