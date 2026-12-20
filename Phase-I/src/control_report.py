"""Predefined controller contrasts, no search. Keep same-energy starts paired."""
from common import *
from itertools import product
def main():
    rows=[];details=[];overview=[]
    for branch in ['attitude','hip']:
        p=RES/branch;sel=readj(p/'selection.json');m=readj(p/'summary.json')
        mode=lambda a:a['mode']if 'mode'in a else ('full'if a['on']=='True'else'off')
        groups=readtab(p/'pairs.csv');runs=readtab(p/'check.csv')
        assert len(groups)*2==len(runs)==m['test']
        for cm in (['off','base','full']if branch=='hip' else ['off','full']):
            data=[a for a in groups if mode(a)==cm];r=[a for a in runs if mode(a)==cm]
            med=lambda c:float(np.median([float(v[c])for v in r]))
            overview.append(dict(branch=branch,mode=cm,n=len(r),complete=sum(a['complete']=='True'for a in r),
                valid=sum(a['success']=='True'for a in r),critical=sum(a['success']=='True' and a['under']=='True' for a in r),
                contact=sum('contact abort'in a['stop']for a in r),rms=med('rms'),abs_delta=med('mean_abs'),net=med('delta'),
                limited=med('limited'),median_energy=med('metabolic'),median_work=med('work'),mean_speed=med('speed'),
                short_peak=np.median([float(a['peak'])for a in data]),max_time=max(float(a['time_s'])for a in r)))
        for other in (['off','base']if branch=='hip'else ['off']):
            for arm,wrap in product('PQ',['original','balanced']):
                q={(int(a['num']),a['key'],mode(a)):a for a in groups if a['arm']==arm and a['wrap']==wrap}
                shared=[]
                for n,k in product(sel['panel'],sel['elites']):
                    a=q[n,k,'full'];b=q[n,k,other]
                    item=dict(branch=branch,compare=other,num=n,key=k,arm=arm,wrap=wrap)
                    for column in ('posture','time_s','mean_speed','peak','rms'):
                        x=float(a[column]);y=float(b[column])
                        item.update({column:x,column+'_other':y,column+'_difference':x-y})
                    shared.append(item)
                details.extend(shared)
                delta=np.array([r['posture_difference']for r in shared])
                rows.append(dict(branch=branch,compare=other,arm=arm,wrap=wrap,n=len(delta),
                         off=np.median([r['posture_other']for r in shared]),on=np.median([r['posture']for r in shared]),
                         high=max(r['posture']for r in shared),gain=np.median(delta),gain_25=np.quantile(delta,.25),gain_75=np.quantile(delta,.75),
                         minimum=delta.min(),maximum=delta.max(),longer=int((delta>1.e-8).sum()),shorter=int((delta< -1.e-8).sum())))
    for name,items in [('differences',details),('paired',rows),('metrics',overview)]:
        table(RES/'hip'/('comparison_'+name+'.csv'),items)
    print([(a['branch'],a['mode'],a['complete'],a['n'])for a in overview])
if __name__=='__main__':main()
