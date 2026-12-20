"""Unseen common Sobol blocks for the pre-selected internal tooth variant(s) only."""
from common import *
from monitor import Meter
import synthesis as sy, final_cross as fc, jaw_joint as jj, pressure_holdout as ph
def run():
    t=time.perf_counter();s=sy.register()
    selected=readj(sy.OUT/'selection.json')['selected']
    if not selected:return
    keys=['H0']+sorted(set(k.split('-')[1] for k in selected))
    gen=fc.heads()
    ranks=readtab(fc.OUT/'ranking.csv')
    assert set(selected)=={r['key'] for r in ranks if r['selected']=='True'}
    rows=[];blocks=[]
    with Meter('joint_jaws',.20) as mon:
        mon.stage='paired'
        z,ok,base=jj.ensemble(s['jaws'],13)
        x=z[ok];b=base[ok];draws=np.repeat(s['jaws'],8192)[ok]
        nom=np.array([list(ph.BASE.values())]);ref=jj.raw_cpu(jj.X0,nom)[0]
        speeds=ph.closure(jj.X0,x)
        archive={}
        for k in keys:
            a=gen[k];mon.stage=k
            rec=jj.geometry(a);radius=rec['radius']
            y=jj.raw_cpu(a,x);archive[k]=y
            ratio=ph.closure(a,x)
            speed=(speeds/ratio).min(1)
            q=(y/b).min(1);both=q/max(1.,radius**2)
            raw=jj.raw_cpu(a,nom)[0]
            for cap in s['q_caps']:
                data=np.minimum(both,cap) if cap is not None else both
                part=[]
                for seed in s['jaws']:
                    m=data[draws==seed]
                    part.append(float(m.mean()))
                    blocks.append(dict(head=k,cap=cap,seed=seed,n=len(m),mean=part[-1]))
                out=dict(head=k,cap=cap,n=len(data),Q=data.mean(),unweighted_blocks=np.mean(part),min_block=min(part),max_block=max(part),
                   above=sum(v>1 for v in part),p10=np.quantile(both,.10),median=np.median(both),p90=np.quantile(both,.90),
                   pos=np.mean(both>1.+1.e-10),gain5=np.mean(both>1.05),loss5=np.mean(both<.95),invalid=np.mean(q<=0),
                   no_slower=np.mean(speed>=1.-1.e-10),median_rate_ratio=np.median(speed),strict_each=np.mean((speed>=1.-1.e-10)&(both>1.+1.e-10)),
                   average_gain=np.mean(np.maximum(data-1.,0)),average_loss=np.mean(np.maximum(1.-data,0)),nominal_M5=raw[0]*.001,
                   nominal_ratio=raw[0]/ref[0],pressure_ratio=raw[0]/ref[0]/radius**2)
                assert abs(out['Q']-(1+out['average_gain']-out['average_loss']))<1.e-12
                rows.append(out)
        np.savez_compressed(sy.OUT/'jaw_forces.npz',parameters=z,valid=ok,variables=list(jj.BANDS),
           tasks=[f'{i}_{j}_{k}' for i,j,k in jj.TASKS],**archive)
    table(sy.OUT/'jaw_metrics.csv',rows);table(sy.OUT/'jaw_blocks.csv',blocks)
    out=dict(eligible=len(x),draws=len(z),heads=keys,evals=len(keys)*len(x)*18,seconds=time.perf_counter()-t,
       q110=[r for r in rows if r['cap']==1.1],selection=sha(sy.OUT/'selection.json'),design=sha(sy.OUT/'design.json'))
    writej(sy.OUT/'jaw_summary.json',out);checkpoint('joint_jaws',**out);print(out)
if __name__=='__main__':run()
