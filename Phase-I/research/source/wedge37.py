"""Sufficient cone test on the complete d, e and f grid histories. See 37_angle.md."""
from time29 import *
from time26 import batch26
import math
def compute(study,grid):
    label='37_'+str(study)+'_'+grid
    folder,runs=data29(study)
    stats=[];allrows=[];t0=time.perf_counter()
    with Meter(label,.8)as meter:
        for b in ('X31','F27'):
            v,w=batch26(folder,runs,b,'K')
            for j in (5,3):
                ids,U=load29(v,w,j)
                z,F=fmt29(b,j,grid)
                X=U.copy()
                plans=[(0,0,0.),(0,0,1.)]
                if b=='X31':plans+=[(30,-1,1.),(30,1,1.)]
                else:plans+=[(0,0,h)for h in (.01,.05,.10,.50)]
                for angle,sign,al in plans:
                    slope=math.tan(math.radians(max(0,angle)))*sign
                    X[:,:,4:]=al*U[:,:,4:]
                    if slope:
                        X[:,:,4]-=slope*U[:,:,5]
                        X[:,:,5]+=slope*U[:,:,4]
                    meter.stage=f'{b}_{j}_{angle}_{sign}'
                    out,cost=temporal(X,F,200,True)
                    # Record dot-product derivatives at every active site.
                    P=F[out['site']]
                    load=U[np.arange(len(ids)),out['step']-1]
                    u=(Mises()@P)[:,:,:4]@load[:,:4,None]
                    m=(Mises()@P)[:,:,4:]
                    v1=m@load[:,4:,None]
                    v2=m@np.stack([-load[:,5],load[:,4]],axis=1)[...,None]
                    h=u+v1*al+v2*slope
                    assert np.max(abs(np.linalg.norm(h[:,:,0],axis=1)-out['peak']))<1.e-7
                    meta=dict(study=study,grid=grid,body=b,region=REGIONS[j],angle=angle,sign=sign,slope=slope,amplitude=al)
                    for i,(q,k)in enumerate(ids):
                        pos=z[out['site'][i]]
                        rec={f:h[i]for f,h in out.items()}
                        allrows.append(dict(**meta,case=q['case'],block=q['block'],law=q['law'],shaft=k,
                            **rec,x=pos.real,y_canonical=pos.imag,dot0=np.sum(u[i]*v1[i]),dot90=np.sum(u[i]*v2[i]),
                            D=float(np.sum(h[i]*v1[i])/rec['peak']),H=float(np.sum(h[i]*v2[i])/rec['peak']),
                            **dict(zip(['F','Mx','My','T','Vx','Vy'],load[i])),load_sha=q['load_sha']))
                    cost['cells']=cost.pop('grid');stats.append(dict(**meta,**cost))
                print(study,grid,b,j,len(allrows),round(time.perf_counter()-t0,2),flush=True)
                del X,U
            del w
            csvout(label+'_peaks.csv',allrows);csvout(label+'_cost.csv',stats)
    print(study,grid,'peaks',len(allrows),'visits',sum(r['visits']for r in stats))
if __name__=='__main__':compute(int(sys.argv[1]),sys.argv[2])
