"""Series 40. Paired controller test from export records. Pure Python 3.9+."""
from check_forces import *
def getmeta():
    """Recompute operational qualification from exported trajectory summaries."""
    f=DATA/'live40'/'runs.csv'
    rows=read(f if f.exists()else '40_runs.csv')
    db={}
    for r in rows:
        a,c,b,l=[r[q]for q in ('arm','case','body','law')]
        require((a,c,b,l)not in db,'duplicate integration')
        require(float(r['mass_kg'])>7206 and abs(float(r['mass_kg'])-7206.495718438044)<1.e-6,'mass')
        n=int(float(r['steps']));us=int(r['us'])
        conv=(int(r['nonconv'])==0 and (l!='box'or(float(r['residual'])<=1.e-12 and float(r['free_residual'])<=1.e-7)))
        ready=n*us>=2000000 and conv
        complete=float(r['time_s'])>=10-us*2.e-8 and not float(r['invalid'])
        posture=(float(r['min_z'])>=2 and float(r['max_sin_pitch'])<.38 and float(r['min_vx'])>0 and float(r['max_abs_y'])<=1.05)
        speed=abs(float(r['mean_mps'])/5.56-1)<=.03
        valid=complete and posture and speed and not int(r['route'])and conv
        require(valid==(r['comparable']=='True')and ready==(r['two_seconds']=='True'and r['converged']=='True'),r['trial'])
        db[a,c,b,l]=dict(row=r,short=ready and not int(r["route"]),valid=valid,block=int(r['block']))
    require(len(db)==768,'40 expected integrations')
    return db

def main():
    meta=getmeta()
    trials={k[1]for k in meta}
    require(len(trials)==32 and set(meta)==set(itertools.product('KSRV',trials,('S15','F27','X31'),('box','disk'))),'40 design')
    top=defaultdict(dict);n=0;err=0.
    for r in read('40_peaks.csv'):
        p=stress(r,'d');n+=1;err=max(err,abs(p-float(r['peak'])))
        a,c,b,l=(r[k]for k in ('arm','case','body','law'))
        w=int(r['window']);k=int(r['alpha'])
        q=meta[a,c,b,l]
        require(r['load_sha']==q['row']['load_sha']and r['full_sha']==q['row']['filtered_sha'],'hashes')
        require(q['short' if w==2 else 'valid']and int(r['step'])in range(1,w*20000+1),'window')
        region=r['region'];j=int(r['shaft'])
        group=top[a,c,b,w,k,region,l]
        require(j not in group and j in ((2,5)if region=='thigh'else(0,3)),'shafts')
        group[j]=p
    keys=set()
    for (a,c,b,l),q in meta.items():
        for w in ([2]if a=='V'else[2,10]):
            if not q['short'if w==2 else 'valid']:continue
            for z,k in itertools.product(['thigh','shank'],[1] if b=='S15'else [1,0]):
                keys.add((a,c,b,w,k,z,l))
    require(set(top)==keys and all(len(t)==2 for t in top.values()),'coverage')
    gaps=defaultdict(list)
    for r in read('40_paths.csv'):
        if int(r['arc'])!=48:continue
        d=float(r['unsigned_lower']);n0=int(r['hit_points'])
        ok=(d>0. and not n0)
        require(bool(int(r['clear']))==ok,'path')
        gaps[r['arm'],r['case'],r['body'],int(r['window'])].append((d,ok))
    rows=[];sums=[];availability=[]
    def med(v):
        u=[z for z in v if z!='']
        return median(u)if u else ''
    for a in 'KSRV':
        for b in ('S15','F27','X31'):
            runs=[v for k,v in meta.items()if k[0]==a and k[2]==b]
            both=[c for c in sorted(trials)if all(meta[a,c,b,l]['valid']for l in ('box','disk'))]
            completed=[q['row']for q in runs if q['row']['complete']=='True']
            availability.append(dict(arm=a,body=b,planned=len(runs),two=sum(q['short']for q in runs),complete=len(completed),
                qualified_laws=sum(q['valid']for q in runs),paired=len(both),completed_mps=med(float(q['mean_mps'])for q in completed),
                not_converged=sum(q['row']['converged']!='True'for q in runs),route=sum(int(q['row']['route'])for q in runs)))
        for w in ([2]if a=='V'else[2,10]):
            ch=[]
            for c in sorted(trials):
                def get(b,k=1):
                    v=[top.get((a,c,b,w,k,j,l))for j,l in CELLS]
                    return [max(x.values())for x in v]if all(v)else []
                x=get('X31');f=get('F27');s=get('S15')
                paired=bool(x and f);ref=bool(x and s)
                deltaF=max(f)-max(get('F27',0)) if f else ''
                deltaX=max(x)-max(get('X31',0)) if x else ''
                g=gaps[a,c,'X31',w]
                require(len(g)==4,'four gaps')
                clear=all(t[1]for t in g)
                marks=metrics(s,x)if ref else {}
                hit=paired and deltaF>0 and deltaX<0
                lower=ref and marks['lower']==1
                score=lower and clear and marks['safe']
                row=dict(arm=a,case=c,block=meta[a,c,'X31','box']['block'],window=w,
                      FX_observed=int(paired),F_delta=deltaF,X_delta=deltaX,both_signs=int(hit),
                      SX_observed=int(ref),base=max(s)if s else '',F=max(f)if f else '',X=max(x)if x else '',
                      ratio=marks.get('whole',''),worst_ratio=marks.get('worst',''),lower=int(lower),
                      free_gap=min(t[0]for t in g)if x else '',clear=int(clear and bool(x)),
                      lower_clear=int(lower and clear),joint=int(score),**{k:marks.get(k,'')for k in COLUMNS})
                rows.append(row);ch.append(row)
            out=dict(arm=a,window=w,planned=len(ch),**{k:sum(r[k]for r in ch)for k in ('FX_observed','both_signs','SX_observed','lower','lower_clear','joint')},
                 **{'median_'+k:med(r[k]for r in ch if r['FX_observed'if k.endswith('delta')else'SX_observed']) for k in ('F_delta','X_delta','ratio','base','X')},
                 observed_miss=','.join(r['case']for r in ch if r['FX_observed'] and not r['both_signs']),
                 peak_records=n,max_tensor_err=err)
            sums.append(out)
            print(a,w,'signs',out['both_signs'],'paired',out['FX_observed'],'lower with gap',out['lower_clear'],'relative pairs',out['SX_observed'],'joint',out['joint'])
    for tag,y in [('availability',availability),('summary',sums),('cases',rows)]:
        target='40_'+tag+'.csv'
        if '--build'in sys.argv and BASE.name=='research':write(target,y)
        else:
            ref=list(read(target))
            require(len(ref)==len(y),'file length')
            for old,new in zip(ref,y):
                for k,h in new.items():
                    if type(h)==float:same(h,old[k],k)
                    else:require(str(h)==old[k],k)
    print('PASS. All 768 motion entries and',n,'peaks checked. Absolute discrepancy',err)
if __name__=='__main__':main()
