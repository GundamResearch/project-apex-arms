"""Common-draw evaluation of every head, using the CPU reference and the 18-condition CUDA kernel."""
from common import *
import pressure_holdout as ph
import jaw_joint as jj, final_cross as fx
from monitor import Meter
OUT=fx.OUT
def main():
    t=time.perf_counter()
    locked=readj(OUT/'protocol.json')
    assert locked['rules']==sha(fx.PROT)
    seeds=locked['seeds'];n_block=4096
    heads=fx.heads()
    assert list(heads)==locked['heads']
    allcodes,details=fx.panel()
    # The four distal leg changes cannot alter a head's gravity, muscle or leverage calculation.
    geo_err=0.
    for k,(a,opt) in allcodes.items():
        original=heads[k.split('-')[-1]]
        G=jj.geometry(a);H=jj.geometry(original)
        err=max(abs(G[v]-H[v])/max(abs(H[v]),1.e-12) for v in G)
        assert err<1.e-10,(k,err)
        geo_err=max(geo_err,err)
    x=np.stack(list(heads.values()),axis=1)
    geom,valid,proxy=jj.query(x)
    raw,ok,base=jj.ensemble(seeds,12)
    P=raw[ok];B=base[ok];blocks=np.repeat(seeds,n_block)[ok]
    nominal=np.array([list(ph.BASE.values())])
    times=ph.closure(jj.X0,nominal)
    tr=ph.closure(jj.X0,P)
    with Meter('final_heads') as mon:
        mon.stage='cuda';y,ms=jj.launch(geom,P,B)
        main=[];block=[];stored={};maximum=0.
        for idx,(key,a) in enumerate(heads.items()):
            mon.stage='cpu_'+key
            g=ph.geometry(a)
            assert min(g['dist'],.95,4.75-g['hinge'])>=g['post'] and max(g['dist'],.95,4.75-g['hinge'])<=g['tip']
            forces=jj.raw_cpu(a,P);stored[key]=forces
            y0=forces/B
            cpu=np.stack([np.min(y0,axis=1),y0[:,0]])
            err=np.max(abs(y[:,idx]-cpu))
            assert err<1.e-8,(key,err)
            maximum=max(maximum,err)
            c=g['radius'];v=ph.stats(key,y0,c,0,np.arange(len(P)))
            for seed in seeds:block.append(ph.stats(key,y0,c,seed,np.flatnonzero(blocks==seed)))
            ref=jj.raw_cpu(a,nominal)[0]
            ratio=tr/ph.closure(a,P)
            u=jj.evaluate(a,detail=True)
            rec=dict(**v,M5_kN=ref[0]*.001,M5_speed_kN=ref[1]*.001,pressure_MPa=ref[0]/(108.692*c*c),
                    reach=proxy[idx,0],rate_proxy=proxy[idx,1],valid=valid[idx],mass_kg=u['mass'],
                    teeth=int(a[25]),lever=a[23],position=a[24],radius=c,rate_min=np.min(times/ph.closure(a,nominal)),
                    finite_rate_median=np.median(ratio.min(1)),cpu_gpu_error=err,
                    min_Q=min(q['capped_mean'] for q in block if q['key']==key),
                    max_Q=max(q['capped_mean'] for q in block if q['key']==key))
            main.append(rec)
            print(key,rec['capped_mean'],rec['min_Q'],rec['max_Q'],err,flush=True)
        mon.stage='archive'
        np.savez_compressed(OUT/'forces.npz',parameters=raw,valid=ok,variables=list(jj.BANDS),
            tasks=[f'{i}_{j}_{k}' for i,j,k in jj.TASKS],**stored)
    for r in main:
        r['relaxed_head']=bool(r['valid'] and r['M5_kN']>main[0]['M5_kN'] and r['capped_mean']>=1 and r['reach']>=.99 and r['rate_proxy']>=.95)
        r['strict_head']=bool(r['relaxed_head'] and r['reach']>=1 and r['rate_proxy']>=1)
    table(OUT/'heads.csv',main);table(OUT/'head_blocks.csv',block)
    score=dict(seeds=seeds,heads=len(heads),sampled=len(raw),usable=len(P),task_evaluations=len(heads)*len(P)*18,
          comparisons=cpu.size*len(heads),maximum_error=maximum,leg_effect=geo_err,cuda_ms=ms,time_s=time.perf_counter()-t,
          relaxed=[q['key'] for q in main if q['relaxed_head']],strict=[q['key'] for q in main if q['strict_head']],
          lock=sha(OUT/'protocol.json'),table=sha(OUT/'heads.csv'),raw=sha(OUT/'forces.npz'))
    writej(OUT/'heads.json',score);checkpoint('full_head_check',**score);print(score)
if __name__=='__main__':main()
