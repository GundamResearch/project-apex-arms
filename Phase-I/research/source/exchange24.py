"""Full-time crossed stress scoring of a selected, late reversal at P32."""
from reversal24 import *
from post24 import gpu,hist21
import contact24
def evaluate_runs():
    cost=[];rows=[];times=[]
    t=time.perf_counter()
    original={(r['body'],r['law'],int(r['shaft'])):r for r in csvin('24_peaks.csv')
              if r['case']=='P32'and r['body']==r['loads']and r['arm']=='N'}
    gpu.run_kernel(np.ones((3,4)),np.ones((9,3)))
    with Meter('24b_exchange',.23)as meter:
        tests=csvin('24b_runs.csv')
        assert len(tests)==12
        repairs=[]
        contact24.kkt.OUT=REV.parent
        for r in tests:
            step=int(r['us']);b=r['body'];l=r['law'];tag=r['trial']
            path=REV/tag/'loads.npz'
            if int(r['repairs']):repairs+=contact24.kkt.trial((REV.name,tag))
            assert sha(path)==r['load_sha']
            with np.load(path)as k:a=filt(k['wrench'],step)
            if len(a)<16520:continue
            meter.stage=f'step{step}'
            for j in REGIONS:
                keys,X=hist21.matrix21({('P32',b,l):a},b,j)
                for shape in BODIES:
                    d=fixed(shape,j)
                    out,q=gpu.collect(d,keys,X,shape,b,j,0.,case_sha={('P32',b,l):r['load_sha']})
                    for v in out:
                        v['us']=step;v['complete']=r['complete'];v['comparable']=r['comparable']
                        v['s']=float(v['step'])*step*1e-6
                        if step==100 and shape==b:
                            old=original[b,l,v['shaft']]
                            assert float(old['observed_lo'])-1.e-4<=v['peak']<=float(old['observed_hi'])+1.e-4
                    rows.extend(out);cost.append(dict(stem=tag,**q))
                    # Full 5 ms visualization series, point value on the base grid.
                    if step==100 and j==5:
                        f=boundary(d)[2]
                        B=X[:,49::50,:].copy()
                        B[:,:,0]/=d['A'];B[:,:,3]*=np.sqrt(3.)
                        y,ii,ms=gpu.run_kernel(B.reshape(-1,4),f)
                        v=y.reshape(2,-1)
                        for k in range(v.shape[1]):
                            times.append(dict(law=l,shape=shape,loads=b,t=.005*(k+1),left=v[0,k],right=v[1,k],worse=v[:,k].max()))
            print(tag,round(time.perf_counter()-t,1),flush=True)
        if repairs:
            assert max(q['bvls']for q in repairs)<1e-9
            csvout('24b_repairs.csv',repairs)
    csvout('24b_exchange.csv',rows);csvout('24b_cost.csv',cost);csvout('24b_clock.csv',times)
    out=[]
    for us,law,reg in itertools.product([100,50,25],LAWS,REGIONS.values()):
        group=[r for r in rows if r['us']==us and r['law']==law and r['region']==reg]
        if not group:continue
        rec=dict(us=us,law=law,region=reg,matched=int(len(group)==8 and all(r['comparable']=='True'for r in group)))
        for c,s in itertools.product(BODIES,BODIES):
            x=[r for r in group if r['body']==c and r['loads']==s]
            v=max(x,key=lambda r:r['peak'])if x else None
            rec[c+'_on_'+s]=v['peak']if v else''
            rec[c+'_time_'+s]=v['s']if v else''
        out.append(rec);print(us,law,reg,rec['matched'],*[round(rec[k],3)if rec[k]else'-'for k in ('S15_on_S15','C_on_S15','S15_on_C','C_on_C')])
    csvout('24b_summary.csv',out)
if __name__=='__main__':evaluate_runs()
