"""Run the motion and active sensing supplement, with the same small input."""
from time import perf_counter
from caps import *
from run import check
from reflex import checks,bilateral
from axis_precision import screen
def main(names=None):
    check()
    t=perf_counter()
    r=Rig()
    p=r.subset(int(os.environ.get('APEX_SUBSET','16')))
    results=[]
    for args in [('68','10','1.025','0.1'),('80','10','1.025','2')]:
        z=screen(r,p,*args)
        assert z['excluded'] and z['area']=='1' and not z['pending'] and z['ambiguity'] is None
        print('exclusion',args,'nodes',z['nodes'],flush=True)
        results.append(z)
    store('radial_'+str(ctx.prec),results)
    part()
    checks()
    bilateral()
    print('PASS. Observation and movement supplement. %.2f s.'%(perf_counter()-t))
if __name__=='__main__':main()
