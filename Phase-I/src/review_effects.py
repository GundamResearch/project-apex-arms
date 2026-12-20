"""Descriptive paired effects on retained comparable trials, without imputing missing cycles."""
from common import *
A=RES/'solver_review/analysis'
def main():
    out=[];s=[];transitions=[];threshold=[];runs=[]
    for method,table0 in [('native',RES/'joint_check/paired.csv'),('fixed',A/'joint_check.csv')]:
        x=readtab(table0)
        prefix={(r['key'],r['control'],r['case']):r for r in x}
        test={(v['key'],v['control'],v['case']):v for v in readtab(A/'joint_check.csv')}
        assert sorted(test)==sorted(prefix)
        def ok(q):return q['complete']=='True' and q['matched']=='True'
        def flag(v):return test[v['key'],v['control'],v['case']]['flagged']=='True'
        for ((k,c,u),v)in prefix.items():
            if k=='Stan-H0':continue
            p=prefix['Stan-H0',c,u]
            transitions.append(dict(method=method,case=u,control=c,both=ok(p)and ok(v),reference=ok(p),candidate=ok(v),
                both_clean=not flag(v)and not flag(p),strict=v['strict']=='True'))
            if not (ok(p)and ok(v)):continue
            row=dict(method=method,trial=u,control=c,flag_pose=flag(v),flag_ref=flag(p),strict=v['strict']=='True')
            for b in ['box','disk']:
                for q in ['cost','model','cap']:
                    name=b+'_'+q
                    row.update({name:float(v[name]),name+'_ref':float(p[name]),name+'_pct':100.*(float(v[name])/float(p[name])-1.)})
            out.append(row)
        subset=[r for r in out if r['method']==method]
        for c in ['all','clean','P','Q']:
            data=[r for r in subset if c=='all' or (c=='clean'and not (r['flag_pose']or r['flag_ref']))or r['trial'][0]==c]
            for var in ['cap','cost','model']:
                b,d=[np.array([r[h+'_'+var+'_pct']for r in data])for h in ['box','disk']]
                row=dict(method=method,subset=c,metric=var,n=len(d),lower_both=int(((b<0)&(d<0)).sum()),higher_both=int(((b>0)&(d>0)).sum()))
                for l,a in [('box',b),('disk',d)]:
                    row.update({l+'_'+k:w for k,w in zip(['min','q25','median','q75','max'],np.quantile(a,[0,.25,.5,.75,1]))})
                    row[l+'_lower']=int((a<0).sum())
                s.append(row)
        for ctrl in ['S4','G19']:
            for zone in ['P','Q']:
                a=[v for v in x if v['key']!='Stan-H0'and v['control']==ctrl and v['arm']==zone]
                passes=[v for v in a if v['strict']=='True']
                counts=[sum((int(v['case'][1:])-1)//8==i for v in passes) for i in range(4)]
                for lim in [90.,92.5,95.,97.5,98.,99.,99.5,100.]:
                    threshold.append(dict(solver=method,control=ctrl,zone=zone,cap=lim,passed=sum(float(q['peak'])<=lim for q in passes)))
                assert len(a)==32
                runs.append(dict(method=method,controller=ctrl,zone=zone,survive=len(passes),
                  **{'block'+str(i+1):n for i,n in enumerate(counts)},worst_omit_one=(sum(counts)-max(counts))/24.,best_omit_one=(sum(counts)-min(counts))/24.))
    for k,data in [('effects',out),('effect_summary',s),('comparable',transitions),('effect_blocks',runs),('threshold',threshold)]:
        table(A/(k+'.csv'),data)
    assert len([r for r in out if r['method']=='fixed'])==14
    print([(r['method'],r['subset'],r['n'],r['metric'],round(float(r['box_median']),3),round(float(r['disk_median']),3),r['lower_both']) for r in s if r['subset']in ['clean','all']])
if __name__=='__main__':main()
