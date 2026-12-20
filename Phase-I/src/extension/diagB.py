"""Keep B17 diagnostic integrations under a different path from F12, even at equal labels."""
from plan12 import *
import recovery
from monitor import Meter
from concurrent.futures import ThreadPoolExecutor
def run():
    grad=RES/'smooth17'
    recovery.DST=RES/'disk_recovery/B17'
    jobs=[]
    for r in readtab(grad/'review/endpoints.csv'):
        if int(r['nonconv']):
            l='_'.join([r['arm'],r['case'],r['cell'],r['law'],r['axis']])
            jobs.append((grad,l,10.))
    with Meter('rcheck_smooth',1.)as meter,ThreadPoolExecutor(3)as pool:
        meter.stage='smooth'
        info=list(pool.map(recovery.check,list(itertools.product(jobs,['passive','extended']))))
    out=dict(group='smooth',rows=info,n=len(info),steps=sum(q['steps']for q in info))
    writej(RES/'disk_recovery/smooth.json',out);checkpoint('retry_smooth',n=len(info),steps=out['steps']);print('B17',len(info),out['steps'])
if __name__=='__main__':run()
