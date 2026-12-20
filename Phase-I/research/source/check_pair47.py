"""Exploratory direct comparison. No reference section, no additional integrations."""
from check_transfer45 import read,require,save45,stress
from collections import defaultdict,Counter
from statistics import median,mean
import itertools,math
def direct():
    values=defaultdict(list); blocks={}; paths=defaultdict(list)
    for r in read('47_peaks.csv'):
        if r['window']!='2' or r['body']=='S15':continue
        a,b,c,k,l=r['arm'],r['body'],r['case'],r['region'],r['law']
        require(r['source']==b and r['alpha']=='1' and r['hz']=='5','own loads')
        require(blocks.setdefault(c,r['block'])==r['block'],'pair')
        val=stress(r,'d')
        values[c,a,b,k,l].append(val)
    for r in read('47_paths.csv'):
        if r['window']=='2'and r['arc']=='48':
            paths[r['case'],r['arm'],r['body']].append(int(r['clear']))
    require(len(values)==32*2*2*2*2 and all(len(q)==2 for q in values.values()),'two sides')
    require(len(blocks)==32 and sorted(Counter(blocks.values()).values())==[4]*8,'blocks')
    require(len(paths)==192 and all(len(v)==4 for v in paths.values()),'clearance coverage')
    counts=Counter();rows=[]
    for c in sorted(blocks):
        rec=dict(case=c,block=int(blocks[c]))
        for a in 'KV':
            bybody={}
            for b in ['S15','R25','X31']:
                rec[a+'_'+b+'_clear']=int(all(paths[c,a,b]))
                if b=='S15':continue
                bybody[b]={(k,l):max(values[c,a,b,k,l])for k in ['thigh','shank']for l in ['box','disk']}
                rec[a+'_'+b]=max(bybody[b].values())
            for k,l in bybody['R25']:
                counts[k]+=int(bybody['R25'][k,l]<bybody['X31'][k,l])
        t,s,u,v=(rec[a+'_'+b]for a in 'KV'for b in ['R25','X31'])
        require(t>s and v>u,'precondition for a unique crossing')
        w=(t-s)/(t-s+v-u)
        require(0<w<1 and abs(((1-w)*t+w*u)-((1-w)*s+w*v))<1e-9,'crossing')
        rec.update(K_R_minus_X=t-s,V_X_minus_R=v-u,w_V=w,
           worst_X_minus_R=max(s,v)-max(t,u),half_X_minus_R=(s+v-t-u)/2,
           worst_R=int(max(s,v)>max(t,u)),equal_R=int(s+v>t+u))
        rows.append(rec)
    save45('47_choice.csv',rows)
    print('Cases with both paths clear',[(b,sum(r['K_'+b+'_clear']*r['V_'+b+'_clear']for r in rows))for b in ('S15','R25','X31')])
    print('R25 lower by region out of 128',dict(counts))
    for k in ('w_V','worst_X_minus_R','half_X_minus_R','K_R_minus_X','V_X_minus_R'):
        vals=[x[k]for x in rows]
        print(k,'minimum median maximum',min(vals),median(vals),max(vals))
    print('R25 lower worst / equal-weight mean',sum(r['worst_R']for r in rows),sum(r['equal_R']for r in rows))
    print('Pooled crossing',mean(r['K_R_minus_X']for r in rows)/mean(r['K_R_minus_X']+r['V_X_minus_R']for r in rows))
if __name__=='__main__':direct()
