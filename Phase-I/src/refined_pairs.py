"""Compare exactly the same 32 S4/P cases at three steps, preserving the post-selection history."""
from common import *
import itertools
OUT=RES/'refined_pairs'
name=['Stan','RC3B'];dts=[100,50,25]
codes=[f'P{i:02}'for i in range(1,33)]
terms=['cap','cost','model'];grounds=['box','disk']
yn=lambda a:a=='True'
def summarize():
    original={(r['key'],r['case']):r for r in readtab(RES/'solver_review/analysis/joint_check.csv')if r['arm']=='P'and r['control']=='S4'}
    assert len(original)==64
    allrows=[];seen=set();legs={}
    for study,count in [('refine',160),('fill_p',368)]:
        root=RES/study
        log=readj(root/'summary.json')
        runs=readtab(root/'runs.csv')
        assert log['n']==len(runs)==count and log['repairs']==sum(int(r['repairs'])for r in runs)
        if log['repairs']:assert readj(root/'independent.json')['n']==log['repairs']
        table0=readtab(root/'cells.csv')
        assert len(table0)*8==count*3
        matched={(r['case'],r['body'],int(r['us']),r['contact'],r['mode']):r for r in runs}
        assert len(matched)==count
        for c in table0:
            code,b,us=c['case'],c['body'],int(c['us'])
            if code=='P00':continue
            k=(code,b,us)
            assert k not in seen
            seen.add(k)
            r=original[c['key'],code]
            a=dict(study=study,case=code,block=(int(code[1:])-1)//8+1,body=b,us=us,strict=yn(c['strict']),qualified=yn(c['qualified']),comparable=yn(c['comparable']),peak=float(c['peak']))
            if us==100:
                for col in ['strict','comparable','qualified']:assert a[col]==yn(r[col])
                assert a['peak']==float(r['peak'])
                for g in grounds:
                    for t in terms:a[g+'_'+t]=float(r[g+'_'+t])
            else:
                q=[matched[k+(g,z)]for g in grounds for z in ['published','local']]
                assert len(set(x['config']for x in q))==1
                assert len(set(x['source_sha']for x in q))==1
                for x in q:
                    assert legs.setdefault((code,b),x['source_sha'])==x['source_sha']
                    assert abs(float(x['time_s'])-float(x['steps'])*us*1e-6)<5.e-8
                assert a['comparable']==all(yn(x['comparable'])for x in q)
                assert a['qualified']==all(yn(x['qualified'])for x in q)
                assert a['peak']==max(float(x['peak'])for x in q)
                for g in grounds:
                    u=matched[k+(g,'local')]
                    a[g+'_cap']=max(float(x['peak'])for x in q if x['contact']==g)
                    for line,t in [('mechanical_J','cost'),('metabolic_J','model')]:
                        a[g+'_'+t]=float(u[line])/float(u['mass_kg'])/max(.01,float(u['travel_m']))
            assert not a['strict']or (a['comparable']and a['qualified']and a['peak']<=100)
            allrows.append(a)
    assert len(allrows)==192 and len(legs)==64
    allrows.sort(key=lambda x:(x['case'],x['body'],-x['us']))
    table(OUT/'panel.csv',allrows)
    lookup={(r['case'],r['body'],r['us']):r for r in allrows}
    contrasts=[];counts=[];trans=[];effects=[]
    for u in dts:
        for code in codes:
            ref,cand=[lookup[code,b,u]for b in name]
            same=ref['comparable']and cand['comparable']
            r=dict(case=code,us=u,common=same,stan=ref['strict'],rc= cand['strict'])
            for t in terms:
                for g in grounds:
                    k=g+'_'+t
                    r[k+'_pct']=(cand[k]/ref[k]-1)*100 if same else ''
                r[t+'_lower']=all(cand[g+'_'+t]<ref[g+'_'+t] for g in grounds)if same else ''
            contrasts.append(r)
        for b in name:
            q=[lookup[c,b,u]for c in codes]
            old={a for a in codes if lookup[a,b,100]['strict']}
            so={r['case'] for r in q if r['strict']}
            counts.append(dict(body=b,us=u,n=len(q),comparable=sum(r['comparable']for r in q),qualified=sum(r['qualified']for r in q),
              strict=len(so),retained=len(old&so),gain=len(so-old),loss=len(old-so),passes=' '.join(sorted(so)),
              **{'block'+str(j):sum(r['strict']and r['block']==j for r in q)for j in range(1,5)}))
    table(OUT/'counts.csv',counts);table(OUT/'contrasts.csv',contrasts)
    allmatch={c for c in codes if all(lookup[c,b,u]['comparable']for u in dts for b in name)}
    for u,subset in itertools.product(dts,['local','common3']):
        keep=[q for q in contrasts if q['us']==u and q['common']and(subset=='local'or q['case']in allmatch)]
        e=dict(us=u,subset=subset,n=len(keep),all_lower=sum(all(q[t+'_lower']for t in terms)for q in keep))
        for t in terms:
            e[t]=sum(q[t+'_lower']for q in keep)
            for g in grounds:
                k=g+'_'+t+'_pct'
                e[k]=np.median([q[k]for q in keep])if keep else ''
        effects.append(e)
    table(OUT/'effects.csv',effects)
    for b in name:
        for c in codes:
            r=[lookup[c,b,u]for u in dts]
            trans.append(dict(body=b,case=c,first=r[0]['study']=='refine',
              **{f'pass_{u}':v['strict']for u,v in zip(dts,r)},
              count=sum(x['strict']for x in r),pattern=''.join('Y'if a['strict']else'.'for a in r)))
    table(OUT/'turnover.csv',trans)
    def totals(b):
        vals=[x for x in trans if x['body']==b]
        return dict(ever=sum(r['count']>0 for r in vals),all=sum(r['count']==3 for r in vals),twice=sum(r['count']==2 for r in vals),
                    passes=[r['case']for r in vals if r['count']==3],common_all=len(allmatch))
    out={b:totals(b)for b in name}
    out['all_comparable']=sorted(allmatch)
    out['n_solves']=sum(readj(RES/p/'summary.json')['n']for p in ['refine','fill_p'])
    assert counts[1]['strict']==9 and counts[3]['retained']==2 and effects[0]['n']==10 and effects[0]['cap']==9
    writej(OUT/'summary.json',out);checkpoint('refined_pairs',**out)
    print('P/S4',out);print(*counts,sep='\n');print(*effects,sep='\n')
if __name__=='__main__':summarize()
