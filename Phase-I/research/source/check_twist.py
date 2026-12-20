"""Pure Python post-processing for 39. Use -B -S. No third-party packages."""
from check_forces import *
def main():
    tables=defaultdict(dict);original={};longpeak={}
    Tmax={(q['body'],q['region']):float(q['Tmax'])for q in read('39_mirror.csv')}
    def key(q):return (q['body'],q['case'],q['law'],q['shaft'])
    for q in read('35_33_peaks.csv'):
        if q['body']==q['source']and q['body']in ('F27','X31'):
            original[key(q),int(float(q['alpha']))]=float(q['peak'])
    for q in read('33_solid_peaks.csv'):
        if q['body']==q['source']and q['body']in ('F27','X31')and(q['window'],q['hz'],q['arm'])==('10','5','K'):
            longpeak[key(q)]=float(q['peak'])
    error=0;count=0;leak=0
    for q in read('39_peaks.csv'):
        s=stress(q,'d');count+=1
        b,c,l,j=key(q);w=int(q['window']);t=int(q['twist']);a=int(q['alpha'])
        u,h,v,r,e,f=(float(q[k])for k in ['axial_bending','torsion','transverse','twist_V','residual_T','residual_V'])
        require(min(u,h,v)>=0 and r*r<=4*v*h+1.e-6,'stress interaction')
        same(s*s,u+t*t*h+a*a*v+a*t*r+t*e+a*f,'reconstructed')
        leak=max(leak,abs(e),abs(f))
        if t<0:error=max(error,abs(s-original[key(q),-1]))
        if w==10 and a==1:same(s,longpeak[key(q)],'ten second primary')
        k=(b,c,w,l,j)
        require((t,a)not in tables[k],'distinct')
        tables[k][t,a]=s
        if w==2:
            tables[k][1,0]=original[key(q),0]
            tables[k][1,1]=original[key(q),1]
        tables[k]['slope']=Tmax[b,q['region']]*float(q['Vmax'])
    cases=[];summary=[]
    for b,c,w in sorted({k[:3]for k in tables}):
        z=[v for k,v in tables.items()if k[:3]==(b,c,w)]
        require(len(z)==8,'complete laws, limbs and segments')
        def top(t,a):return max(y[t,a]for y in z)
        upper=top(1,1);low=top(1,0);slope=max(y['slope']for y in z)
        frac=abs(upper-low)/slope*1000.
        row=dict(body=b,case=c,window=w,with_V=upper,without_V=low,delta=upper-low,
            per_metre=slope,origin_bound_mm=frac,zero_T_noV='',zero_T_withV='',zero_T_change='',flipped_T='')
        if w==2:row.update(zero_T_noV=top(0,0),zero_T_withV=top(0,1),zero_T_change=top(0,1)-top(0,0),flipped_T=top(-1,1))
        cases.append(row)
    for w in (2,10):
        A,B=[{r['case']:r for r in cases if r['body']==b and r['window']==w}for b in ('F27','X31')]
        common=sorted(set(A)&set(B))
        hit=[k for k in common if A[k]['delta']>0 and B[k]['delta']<0]
        if w==2:require(len(common)==64,'early denominator')
        for b,z in [('F27',A),('X31',B)]:
            vals=[r['delta']for r in z.values()]
            row=dict(window=w,body=b,n=len(z),positive=sum(v>0 for v in vals),negative=sum(v<0 for v in vals),median=median(vals),
                paired=len(common),both=len(hit),paired_median=median(z[c]['delta']for c in common),
                radius_mm=min(r['origin_bound_mm']for r in z.values()),zero_T_fails='',zero_T_min='',zero_T_median='',reversal_peak_error=error,
                peak_cross_leak=leak,records=count)
            if w==2:
                test=[r['zero_T_change']for r in z.values()]
                row.update(zero_T_fails=sum(v<-.001 for v in test),zero_T_min=min(test),zero_T_median=median(test))
            summary.append(row)
            print(w,b,'both',len(hit),'of',len(common),'median',round(row['paired_median'],4),'offset',round(row['radius_mm'],4),'zero T min',row['zero_T_min'])
    if '--build'in sys.argv and BASE.name=='research':
        write('39_cases.csv',cases);write('39_summary.csv',summary)
    else:
        for k,v in [('cases',cases),('summary',summary)]:
            ref=list(read('39_'+k+'.csv'))
            require(len(ref)==len(v),'group size')
            for a,b in zip(ref,v):
                for key0,x in b.items():
                    if type(x)==float:same(a[key0],x,key0)
                    else:require(a[key0]==str(x),key0)
    print('PASS. Mirror identity paired peak discrepancy (MPa)',error,'max selected leakage (MPa^2)',leak,'records',count)
if __name__=='__main__':main()
