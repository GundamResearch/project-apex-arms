"""Check the common-load contrast, integrated metrics and individual peak tensors."""
from check_forces import *
def main():
    constants={}
    for row in read('41_forms.csv'):
        constants[row['body'],row['mesh'],row['kind']]=[[(1 if i==j else 2)*float(row[f'm{i}{j}'])for j in range(i,6)] for i in range(6)]
    packed=defaultdict(dict);original={};largest=0.;known=0;count=0
    for r in read('35_33_peaks.csv'):
        if r['source']=='S15' and r['body']in ('X31','F27')and r['region']=='thigh':
            original[r['body'],r['case'],r['law'],r['shaft'],int(float(r['alpha']))]=r
    for r in read('41_peaks.csv'):
        b,g,k,c,l,j=[r[t]for t in ('body','mesh','kind','case','law','shaft')]
        a=int(r['alpha']);y=float(r['peak']);count+=1
        if k=='point':
            val=stress(r,'d')
            if g=='d':
                prev=original[b,c,l,j,a];known+=1
                same(y,prev['peak'],'same history')
                require(prev['load_sha']==r['load_sha']and prev['step']==r['step'],'source')
        else:
            x=[float(r[key])for key in ('F','Mx','My','T','Vx','Vy')]
            M=constants[b,g,k]
            val=sqrt(sum(x[i]*x[j]*M[i][j-i]for i in range(6)for j in range(i,6)))
        delta=abs(y-val)
        same(y,val,'41 metric')
        largest=max(largest,delta)
        q=packed[g,k,c,b,a]
        require((l,j)not in q,'duplicate')
        q[l,j]=y
    require(len(packed)==3*3*64*2*2 and all(set(z)==set(itertools.product(('box','disk'),('2','5')))for z in packed.values()),'coverage')
    cases=[];summary=[]
    for g,k in itertools.product('def',('point','rms','energy')):
        cohort=[]
        for c in sorted({z[2]for z in packed}):
            r=dict(mesh=g,kind=k,case=c)
            for b in ('F27','X31'):
                off=max(packed[g,k,c,b,0].values());on=max(packed[g,k,c,b,1].values())
                r[b+'_off']=off;r[b+'_on']=on;r[b+'_delta']=on-off
            r['both']=int(r['F27_delta']>0 and r['X31_delta']<0)
            cohort.append(r)
        cases+=cohort
        row=dict(mesh=g,kind=k,n=len(cohort),opposite=sum(r['both']for r in cohort),matched_35=known,count=count,peak_error=largest)
        for b in ('F27','X31'):
            v=[r[b+'_delta']for r in cohort]
            row.update({b+'_up':sum(h>0 for h in v),b+'_down':sum(h<0 for h in v),b+'_med':median(v),b+'_min':min(v),b+'_max':max(v)})
        summary.append(row)
        print(g,k,row['opposite'],'of',row['n'],'medians',round(row['F27_med'],5),round(row['X31_med'],5))
    for name,rows in [('41_cases.csv',cases),('41_summary.csv',summary)]:
        if '--build'in sys.argv and BASE.name=='research':write(name,rows)
        else:
            old=list(read(name));require(len(rows)==len(old),'n')
            for a,b in zip(old,rows):
                for key,x in b.items():
                    if type(x)==float:same(a[key],x,key)
                    else:require(str(x)==a[key],key)
    print('PASS',count,'peaks and',known,'prior matches, max discrepancy',largest)
if __name__=='__main__':main()
