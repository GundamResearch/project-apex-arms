"""Keep V15 diagnostic integrations under a different path from F12, even at equal labels."""
from plan12 import *
import recovery
from monitor import Meter
from concurrent.futures import ThreadPoolExecutor
def run():
    grad=RES/'universal15'
    recovery.DST=RES/'disk_recovery/V15'
    jobs=[]
    for r in readtab(grad/'review/endpoints.csv'):
        if int(r['nonconv']):
            l='_'.join([r['arm'],r['case'],r['cell'],r['law'],r['axis']])
            jobs.append((grad,l,10.))
    with Meter('rcheck_universal',1.)as meter,ThreadPoolExecutor(3)as pool:
        meter.stage='universal'
        info=list(pool.map(recovery.check,list(itertools.product(jobs,['passive','extended']))))
    out=dict(group='universal',rows=info,n=len(info),steps=sum(q['steps']for q in info))
    writej(RES/'disk_recovery/universal.json',out);checkpoint('retry_universal',n=len(info),steps=out['steps']);print('V15',len(info),out['steps'])
if __name__=='__main__':run()
