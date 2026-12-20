"""One additional local search in the smooth family, before motion tests."""
from compare17 import *
def run():
    elapsed=time.perf_counter()
    batches=[('Thigh',[16.,17.,18.,19.,20.,21.,22.,23.,24.],[4.8,5.5,6.2,7.,7.8,8.6],[7.,9.,11.,13.,15.,17.,19.],[0],[0],[0,1,2]),
             ('Shank',[18.,19.,20.,21.,22.],[5.,6.,8.,10.],[3.,4.,6.],[6.,8.,10.,12.],[-8.,-5.,-2.,1.],[1,2])]
    rows=[];refined=[];trials=0
    for part,e,m,w,g,b,rule in batches:
        plan=list(itertools.product([part],[2],e,m,w,g,b,rule))
        trials+=len(plan)
        base(part,2);baseline(part)
        with Meter('B17_local_'+part,1.)as meter,ThreadPoolExecutor(5)as pool:
            meter.stage='rough'
            batch=[]
            for i,v in enumerate(pool.map(opt,plan)):
                if not v:continue
                row=v[0]
                row.update(index=i,origin='adaptive',uid=part[0]+str(i))
                rows.append(row);batch.append(row)
            print(part,'attempts',len(plan),'passed',len(batch),'seconds',time.perf_counter()-elapsed,flush=True)
            table(D/'refocus.csv',rows)
            batch=[q for q in batch if q['min_guard_mm']>=5 and q['J']>1.1 and q['q95']<.99]
            wanted={}
            for k in ['worst','q95']:
                for row in sorted(batch,key=lambda z:z[k])[:55]:wanted[row['uid']]=row
            meter.stage='fine'
            adjusted=list(pool.map(check,wanted.values()))
        refined.extend(adjusted)
        if refined:table(D/'refine.csv',refined)
        valid=[v for v in adjusted if v['J125']>=1.1 and v['tau125']<=.98 and v['component_diff']<=.05]
        for limit in [1.,1.1,1.25]:
            choices=[v for v in valid if v['qmax125']<=limit]
            if choices:
                for key in ['worst','tau125']:
                    z=min(choices,key=lambda v:v[key])
                    print(part,limit,z['uid'],*[round(float(z[k]),4)for k in ['worst','J125','tau125','component_diff','min_guard_mm','qmax125']],flush=True)
    checkpoint('B17_refocus',tested=trials,n=len(rows),fine=len(refined),seconds=time.perf_counter()-elapsed,sha=sha(D/'refine.csv'))
if __name__=='__main__':run()