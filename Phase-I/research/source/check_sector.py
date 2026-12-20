"""Finite angular sector across mesh families. Pure Python peak-level audit."""
from check_forces import *
import math
def run(n,g):
    peaks=defaultdict(list)
    for r in read(f'37_{n}_{g}_peaks.csv'):
        stress(r,g)
        peaks[r['body'],r['case'],float(r['amplitude']),int(r['sign'])].append(r)
    assert all(len(v)==8 for v in peaks.values())
    cases=sorted({k[1]for k in peaks})
    require(len(cases)==(32 if n==31 else 64),'sector cohort')
    out=[]
    for c in cases:
        def val(b,a=1.,s=0):
            v=max(peaks[b,c,a,s],key=lambda q:float(q['peak']))
            return float(v['peak']),v
        z0,_=val('F27',0.)
        z1,top=val('F27',1.)
        x0,_=val('X31',0.)
        hi=max(val('X31',1.,s)[0]for s in (-1,1))
        x1,_=val('X31')
        D,H=float(top['D']),float(top['H'])
        slope=D*math.sqrt(3)/2-abs(H)*.5 if D>=0 else D-abs(H)*.5
        intercept=z1-D-z0
        guard=intercept+min(slope/2,slope)
        limit=max(0.,(1.e-6-intercept)/slope)if slope>0 else (0. if guard>1.e-6 else 2.)
        xguard=(x0-hi)*math.sqrt(3)/4
        require(slope<=D+1.e-8 and intercept<1.e-6 and (.5*D+intercept)<=val('F27',.5)[0]-z0+1.e-6,'support plane')
        out.append(dict(study=n,grid=g,case=c,block=top['block'],X0=x0,X1=x1,F0=z0,F1=z1,D=D,H=H,slope=slope,
            floor=limit,guard_F=guard,guard_X=xguard,positive=int(guard>1.e-6),negative=int(xguard>1.e-6),
            joint=int(min(guard,xguard)>1.e-6),**{'delta_'+str(k):val('F27',.01*k)[0]-z0 for k in [1,5,10,50,100]}))
    rec=dict(study=n,grid=g,n=len(out),X=sum(r['negative']for r in out),F=sum(r['positive']for r in out),
        joint=sum(r['joint']for r in out),floor=max(r['floor']for r in out),
        F_guard=min(r['guard_F']for r in out),X_guard=min(r['guard_X']for r in out),
        X_median=median(r['X1']-r['X0']for r in out),F_median=median(r['F1']-r['F0']for r in out),
        **{'up_'+str(k):sum(r['delta_'+str(k)]>0 for r in out)for k in (1,5,10,50,100)})
    print(n,g,'both',rec['joint'],'of',len(out),'floor %.4f'%rec['floor'],'F, X margins %.4f %.4f'%(rec['F_guard'],rec['X_guard']),'up at 1%',rec['up_1'])
    return out,rec
def main():
    checks=[];summary=[]
    for n in (31,33):
        for g in ('d','e','f'):
            if not (DATA/f'37_{n}_{g}_peaks.csv').exists():continue
            d,s=run(n,g);checks+=d;summary.append(s)
    if '--build'in sys.argv and BASE.name=='research':
        write('37_cases.csv',checks);write('37_summary.csv',summary)
    else:
        rows=list(read('37_cases.csv'))
        require(len(rows)==len(checks)==288,'finite-angle count')
        for a,b in zip(rows,checks):
            for k,v in b.items():
                if type(v)==float:same(a[k],v,k)
                else:require(a[k]==str(v),k)
    print('PASS. Conditional support bounds evaluated on discrete grids.')
if __name__=='__main__':main()
