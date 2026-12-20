"""Standard-library replay of the stress-angle sufficient tests."""
from check_forces import *
import math
def run(n,grid):
    original={(r['body'],r['case']):r for r in read('35_cases.csv')if r['source']==r['body']and int(r['study'])==n}
    bags=defaultdict(dict)
    file=f'36_{n}_{grid}_peaks.csv'
    for a in read(file):
        b=a['body'];c=a['case'];h=int(a['angle']);s=int(a['sign'])
        same(math.tan(math.radians(max(h,0)))*s,a['slope'],'slope')
        t=stress(a,'d');key=(b,c,h,s)
        k=(a['law'],a['shaft'])
        require(k not in bags[key],key)
        bags[key][k]=(t,a)
    require(all(len(v)==8 for v in bags.values()),'missing shafts')
    def top(b,c,h,s):return max(bags[b,c,h,s].values(),key=lambda a:a[0])
    ids=sorted({k[1]for k in bags})
    require(len(ids)==(32 if n==31 else 64),'angle count')
    rows=[];tab=[]
    for c in ids:
        (x0,_),(x1,_)=[top('X31',c,h,0)for h in (-1,0)]
        (f0,u),(f1,_)=[top('F27',c,h,0)for h in (-1,0)]
        if grid=='d':
            for b,z,v in [('F27',f0,f1),('X31',x0,x1)]:
                same(z,original[b,c]['zero'],c);same(v,original[b,c]['one'],c)
        for a in (range(0,31,5)if grid=='d'else[0]):
            plus,minus=[top('X31',c,a,s)[0]for s in (1,-1)]if a else (x1,x1)
            slack=x0-max(plus,minus)
            direction=float(u['dot0'])-abs(float(u['dot90']))*math.tan(math.radians(a))
            tx=int(slack>1.e-6);tf=int(direction>1.e-5)
            if tf:require(f1>f0,'F27 derivative sign')
            if tx:require(x1<x0,'X31 inequality')
            rows.append(dict(study=n,grid=grid,case=c,angle=a,zero_X=x0,one_X=x1,zero_F=f0,one_F=f1,
                plus=plus,minus=minus,slack_MPa=slack,derivative_half_MPa2=direction,down=tx,up=tf,both=tx*tf))
    for a in sorted({r['angle']for r in rows}):
        group=[r for r in rows if r['angle']==a]
        h=dict(study=n,grid=grid,angle=a,count=len(group),**{k:sum(r[k] for r in group)for k in ('down','up','both')},
            min_slack=min(r['slack_MPa']for r in group),min_dot=min(r['derivative_half_MPa2']for r in group),
            down_measured=sum(r['one_X']<r['zero_X']for r in group),up_measured=sum(r['one_F']>r['zero_F']for r in group),
            med_X=median(r['one_X']-r['zero_X']for r in group),med_F=median(r['one_F']-r['zero_F']for r in group))
        tab.append(h)
        print(n,grid,a,'deg   X, F, both   ',h['down'],h['up'],h['both'],'/',len(group),'  min slack %.3f MPa'%h['min_slack'])
    return rows,tab
def main():
    cases=[];summaries=[]
    for grid in ['d','e']:
        for n in [31,33]:
            if not (DATA/f'36_{n}_{grid}_peaks.csv').exists():continue
            q,v=run(n,grid);cases+=q;summaries+=v
    if '--build'in sys.argv and BASE.name=='research':
        write('36_cases.csv',cases);write('36_summary.csv',summaries)
    else:
        packed=list(read('36_cases.csv'))
        require(len(packed)==len(cases)==768,'angle table')
        for a,b in zip(packed,cases):
            for k,v in b.items():
                if isinstance(v,float):same(a[k],v,k)
                else:require(a[k]==str(v),k)
    print('PASS. Conditional sufficient tests. Computed points and floating point error checks only.')
if __name__=='__main__':main()
