"""Additional post-selection torsion sensitivity. No effect on choice or scoring."""
from plan12 import *
from section_fem import warping
from monitor import Meter
def run():
    sec=readj(ROOT/'publication/data/V15_shapes.json')
    out=[];dest=RES/'universal15'
    with Meter('V15_warp',.7)as meter:
        for part in ('Thigh','Shank'):
            for body in 'SV':
                key='Right'+part;m=sec[key][body]
                grid=np.array([list(r)for r in m['rows']])[::-1]=='1'
                for refine in [1,2,4]:
                    meter.stage=f'{part}_{body}_{refine}'
                    val,xy,sigma=warping(grid,m['pitch'],refine)
                    assert val['domains']==(1 if part=='Thigh'else 2)
                    if refine>1:assert val['J']<=out[-1]['J']+1.e-12
                    print(meter.stage,val['elements'],val['J'],val['q95_unit_tau'],val['weak_residual'],flush=True)
                    out.append(dict(part=part,body=body,refine=refine,**val))
                    if refine==2:
                        np.savez_compressed(dest/f'shear_{body}_{part}.npz',positions=xy,unit_shear=sigma[:,-1])
                table(dest/'warping.csv',out)
    table(ROOT/'publication/data/V15_warping.csv',out)
    checkpoint('V15_torsion',n=len(out),elements=sum(int(q['elements'])for q in out),sha=sha(dest/'warping.csv'))
if __name__=='__main__':run()