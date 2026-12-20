"""Scalar reintegration and independent spatial maximization at every retained window maximum."""
from check_forces import *
from bisect import bisect_right
def main():
    by=defaultdict(list)
    for q in read('42_columns.csv'):
        v=by[q['mesh'],q['body']]
        require(len(v)==int(q['col']),'column order')
        v.append((float(q['mm2']),[float(q[f'm{i}{j}'])*(1 if i==j else 2.) for i in range(6)for j in range(i,6)]))
    base={(q['mesh'],q['case']):q for q in read('41_cases.csv')if q['kind']=='rms'}
    peaks={};delta=0.;n=0
    for q in read('42_peaks.csv'):
        b,g,c=q['body'],q['mesh'],q['case']
        h=int(q['fraction128']);f=h/128.
        a=int(q['alpha']);key=(g,h,c,b,a)
        require(key not in peaks,'unique peak')
        v=float(q['peak']);peaks[key]=v;n+=1
        require(float(q['pruned_hi'])<v and int(q['step'])in range(1,40001),'peak indexing')
        col=by[g,b]
        x=[float(q[key])for key in ('F','Mx','My','T','Vx','Vy')]
        ch=[x[i]*x[j]for i in range(6)for j in range(i,6)]
        area=sum(r[0]for r in col)
        # Piecewise constant over a period of unit material area.
        edges=[0.];val=[0.];sq=[]
        for w,m in col:
            z=sum(map(float.__mul__,ch,m))
            require(z>0 and w>0,'positive local stress or area')
            sq.append(z)
            edges.append(edges[-1]+w/area);val.append(val[-1]+z*w/area)
        edges[-1]=1.
        def F(t):
            j=int(t);y=t-j
            k=bisect_right(edges,y)-1
            return j*val[-1]+val[k]+(y-edges[k])*sq[k]
        t=float(q['start'])
        fixed=sqrt((F(t+f)-F(t))/f)
        best=max(max(F(u+f)-v,v+val[-1]-F(1.+u-f))for u,v in zip(edges,val))
        opt=sqrt(best/f)
        delta=max(delta,abs(fixed-v),abs(opt-v))
        same(v,fixed,'window at retained coordinate')
        same(v,opt,'all boundary-aligned candidates')
        if h==128:same(v,base[g,c][b+('_on'if a else'_off')],'complete section')
    require(len(peaks)==64*2*2*13*3,'case count')
    cases=[];summary=[]
    for g,h in sorted(set(k[:2]for k in peaks)):
        rows=[]
        for c in sorted({k[2]for k in peaks}):
            row=dict(mesh=g,fraction128=h,case=c)
            for b in ('F27','X31'):
                on=peaks[g,h,c,b,1];off=peaks[g,h,c,b,0]
                row[b+'_delta']=on-off
            row['opposite']=int(row['F27_delta']>0 and row['X31_delta']<0)
            rows.append(row)
        cases+=rows
        row=dict(mesh=g,fraction128=h,area_mm2=27490.909090909*h/128.,n=len(rows),opposite=sum(x['opposite']for x in rows),max_difference=delta)
        for b in ('F27','X31'):
            d=[r[b+'_delta']for r in rows]
            row.update({b+'_med':median(d),b+'_up':sum(x>0 for x in d),b+'_down':sum(x<0 for x in d),
                        b+'_min':min(d),b+'_max':max(d)})
        summary.append(row)
    for g in 'def':print(g,'opposite',[r['opposite']for r in summary if r['mesh']==g])
    for name,y in [('42_cases.csv',cases),('42_summary.csv',summary)]:
        if '--build'in sys.argv and BASE.name=='research':write(name,y)
        else:
            old=list(read(name));require(len(y)==len(old),name)
            for r,t in zip(old,y):
                for k,x in t.items():
                    if type(x)==float:same(x,r[k],k)
                    else:require(str(x)==r[k],k)
    print('PASS. Checked',n,'spatial optima, peak discrepancy',delta)
if __name__=='__main__':main()
