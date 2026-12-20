"""Regression for a 3 micrometre rounding issue in the original pilot. Run from root."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ode import *
def main():
    d=W/'identity'
    assert abs(evaluate(X0,detail=True)['leg']-1)<1e-15
    with ThreadPoolExecutor(2) as pool:
        f=pool.submit(run,X0,'ref',d,trace=50)
        g=pool.submit(run,X0,'roundtrip',d,trace=50,threshold=100.)
        r,s=f.result(),g.result()
    u,v=[np.load(d/tag/'trace.npz') for tag in ['ref','roundtrip']]
    stats={k:float(np.max(abs(u[k]-v[k]))) for k in ['states','stress','grf','energy']}
    summary=dict(max_difference=stats,steps=r['steps'],peak=r['peak_MPa'],travel=r['travel_m'],v=r['mean_mps'],exact=all(x==0 for x in stats.values()))
    writej(RES/'gait_identity.json',summary);print(summary)
    assert summary['exact'] and r['pass'] and s['pass']
    assert abs(r['peak_MPa']-99.24787254433096)<.00005
if __name__=='__main__':main()