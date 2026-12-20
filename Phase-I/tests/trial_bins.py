"""Second computation from raw bin peaks and single-call metadata before independent reduction.
Use only complete balanced panels. No analytical routines are shared with publication/source.
"""
from pathlib import Path
import gzip,collections,math,statistics,itertools
from common import *
def check(term=False):
    def trial(k,b,c,n):
        readings={};ok=True;strength=0;loss={}
        for l,m in itertools.product(['disk','box'],['local','published']):
            d=RES/k/'runs'/f'N_{c}_{b}_{l}_{m}';q=readj(d/'meta.json')
            assert q['body']==b and q['case']==c
            if n:assert q['config']==n
            ok=ok and q['comparable']
            strength=max(strength,max(q['peak'+str(i)]for i in range(6)))
            with gzip.open(d/'bins.csv.gz','rt')as h:
                r=list(csv.DictReader(h))[:8]
            if len(r)<8:continue
            assert abs(float(r[-1]['end_s'])-2.)<1e-7
            p=readings.setdefault(l,[0.,0.,0.])
            for row in r:
                for j in range(6):p[j%3]=max(p[j%3],float(row['s'+str(j)]))
            loss[l]=max(loss.get(l,-math.inf),q['mechanical_J']/q['travel_m']/q['mass_kg'])
        return dict(motion=ok,peak=strength,readings=readings if len(loss)==2 and all(readj(RES/k/'runs'/f'N_{c}_{b}_{l}_{m}'/'meta.json')['bins']>=8 for l,m in itertools.product(loss,['local','published']))else{},cost=loss)
    def assess(x,y):
        obs=len(x['readings'])==len(y['readings'])==2
        both=whole=sign=cost=valid=False;r=None
        valid=x['motion']and y['motion']
        if obs:
            combos=[(x['readings'][l],y['readings'][l])for l in ('box','disk')]
            r=max(b[i]/a[i]for a,b in combos for i in (0,2))
            both=r<1;whole=all(max(b)<max(a)for a,b in combos)
            sign=whole and all(b[0]>a[0]for a,b in combos)
            cost=valid and all(y['cost'][l]<x['cost'][l]for l in ('disk','box'))
        return dict(observed=obs,ratio=r,both=both,signs=sign,whole=whole,stress=whole and both,S_motion=x['motion'],D_motion=y['motion'],paired=valid,mechanical=cost,stress_motion_cost=both and whole and cost,
            screen100=y['motion']and y['peak']<=100,screen160=y['motion']and y['peak']<=160)
    def summary(batch):
        return {**{v:sum(int(k[v])for k in batch)for v in batch[0]if v!='ratio'},'median':statistics.median(k['ratio'] for k in batch if k['observed']),'n':len(batch)}
    out={};d={}
    for b in (['S','R','U','G','D06','D12','D18']if term else ['S','R','U']):
        rows=[]
        for band in 'PQ':
            for j in range(1,33):
                c=band+f'{j:02d}'
                d[c,b]=trial('coverage14' if b=='U' else 'gradient14',b,c,None)
                rows.append(assess(d[c,'S'],d[c,b]))
            out[band+'_'+b]=summary(rows[-32:])
        out['both_'+b]=summary(rows)
        print(b,out['both_'+b],flush=True)
    if term:
        for u in [False,True]:
            lev=['G','D06','D12','D18','R']+(['U']if u else[])
            vals=[q for (c,b)in d if b=='S' and all((s:=d[c,x])['readings']for x in ['S']+lev) for q in [c]]
            out['common'+str(len(lev))]=dict(n=len(vals),median={b:statistics.median(assess(d[c,'S'],d[c,b])['ratio']for c in vals)for b in lev})
            print(out['common'+str(len(lev))],flush=True)
    with gzip.open(ROOT/'publication/data/T13_test.csv.gz','rt',encoding='utf-8-sig')as h:
        refs=list(csv.DictReader(h))
    for role in ['S4','fromS','fromR']:
        a=[]
        for row in readtab(RES/'replica14/roles.csv'):
            if row['role']!=role or row['arm']!='N':continue
            c=row['case']
            u=[r for r in refs if r['case']==c and r['body']=='S'and r['vector']==row['vector']]
            assert len(u)==4 and all(r['xml']==row['reference']for r in u)
            ok=all(r['comparable']=='True'for r in u)
            support=min(int(r['bins'])for r in u)>=8
            x=dict(motion=ok,readings={l:[max(float(r[f's{i}_2'])for r in u if r['contact']==l)for i in range(3)]for l in ('box','disk')}if support else{},
                cost={l:max(float(r['mechanical_J'])/float(r['mass_kg'])/float(r['travel_m'])for r in u if r['contact']==l)for l in ('box','disk')}if ok else{})
            a.append(assess(x,trial('replica14',row['cell'],c,row['candidate'])))
        if a:
            out['C14_'+role]=summary(a);print(role,out['C14_'+role],flush=True)
    writej(W/'edition12'/('raw_check2.json'if term else'raw_check1.json'),out)
if __name__=='__main__':check('--all'in sys.argv)