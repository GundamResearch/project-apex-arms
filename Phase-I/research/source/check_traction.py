"""Recompute a held traction intervention, including both motions, from recorded tensor components."""
from check_transfer45 import read,save45,stress,require
from check_forces import DATA,same
import itertools,csv,math
from statistics import median
from collections import defaultdict,Counter
def records(n,name):
    path=DATA/f'live{n}'/name
    return read(path if path.is_file()else f'{n}_'+name)
def run(n):
    cfg={r['case']:r for r in records(n,'settings.csv')}
    require(len(cfg)==32,'settings')
    if n==48:
        seeds={int(r['seed'])for r in cfg.values()}
        require(seeds==set(range(48121601,48121609)),'seeds')
        for old in (24,25,27,31,33,40,47):
            require(not seeds&{int(r['seed'])for r in records(old,'settings.csv')if r.get('seed')},'overlap')
    db={};active={};fields=defaultdict(dict);paths=defaultdict(dict)
    inp={r['stem']:r for r in records(n,'inputs.csv')}
    for r in records(n,'runs.csv'):
        c,a,b,l=r['case'],r['arm'],r['body'],r['law']
        if b=='S15':continue
        x=inp[r['stem']]
        require(x['hash']==r['source_sha'] and abs(float(x['mass'])-7206.495718438044)<1e-5,'mass or hash')
        require(abs(float(x['muscle_volume'])-3.4122720893)<1.e-7,'muscle volume')
        require(r['seed']==cfg[c]['seed']and r['block']==cfg[c]['block'],'settings mismatch')
        require((c,a,b,l)not in db and r['us']=='50','duplicate')
        db[c,a,b,l]=r
        ok=(int(float(r['steps']))>=40000 and int(r['nonconv'])==0 and not int(r['route'])and
            (l!='box'or (float(r['residual'])<=1e-12 and float(r['free_residual'])<=1e-7)))
        require(ok==(r['two_seconds']=='True' and r['converged']=='True'and not int(r['route'])),'flags')
        active[c,a,b,l]=ok
    require(set(db)==set(itertools.product(cfg,'KV',('R25','X31'),('box','disk'))),'jobs')
    for c,a in itertools.product(cfg,'KV'):
        require(inp[f'{a}_{c}_R25']['common']==inp[f'{a}_{c}_X31']['common'],'controller')
    error=0.;count=0
    for r in read(f'{n}_peaks.csv'):
        if r['window']!='2'or r['body']=='S15':continue
        b,c,a,l=r['body'],r['case'],r['arm'],r['law']
        t=db[c,a,b,l]
        require(active[c,a,b,l]and r['load_sha']==t['load_sha']and r['full_sha']==t['filtered_sha'],'lineage')
        require(r['source']==b and r['alpha']=='1'and r['hz']=='5'and 1<=int(r['step'])<=40000,'readout')
        key=r['region'],int(r['shaft'])
        y=stress(r,'d')
        require(key not in fields[c,a,b,l],'duplicate region')
        fields[c,a,b,l][key]=y;error=max(error,abs(y-float(r['peak'])));count+=1
    for r in read(f'{n}_paths.csv'):
        if r['window']!='2'or r['arc']!='48'or r['body']=='S15':continue
        b,c,a,l=r['body'],r['case'],r['arm'],r['law']
        require(r['trace']==db[c,a,b,l]['trace_sha'],'path hash')
        clear=int(not int(r['hit_points'])and float(r['unsigned_lower'])>0)
        require(clear==int(r['clear']) and r['region']not in paths[c,a,b,l],'path')
        paths[c,a,b,l][r['region']]=clear
    for k,v in active.items():
        if v:
            require(len(fields[k])==4 and len(paths[k])==2,'coverage')
            require(sorted(t for t,_ in fields[k])==['shank','shank','thigh','thigh'],'regions')
        else:require(not fields[k],'ineligible')
    def estimate(c):
        ok=all(active[c,a,b,l] for a,b,l in itertools.product('KV',('R25','X31'),('box','disk')))
        keep=ok and all(all(paths[c,a,b,l].values())for a,b,l in itertools.product('KV',('R25','X31'),('box','disk')))
        r=dict(paired=int(ok),clear=int(keep),mu=float(cfg[c]['traction']))
        for a,b in itertools.product('KV',('R25','X31')):
            r[a+'_'+b]=max(max(fields[c,a,b,l].values())for l in ('box','disk'))if ok else ''
        x,y,z,h=(r[a+'_'+b]for a in 'KV'for b in ('R25','X31'))
        A=x-y if ok else '';B=h-z if ok else ''
        w=A/(A+B)if ok and A>0 and B>0 else ''
        r.update(A=A,B=B,w=w,worst_R=int(keep and max(x,z)<max(y,h)),equal_R=int(keep and x+z<y+h))
        return r
    rows=[]
    for i in range(1,17):
        p,q=['%s%02d'%(k,i)for k in 'PQ']
        for field in cfg[p]:
            if field not in ('case','traction'):require(cfg[p][field]==cfg[q][field],'unpaired '+field)
        a,b=estimate(p),estimate(q)
        same(b['mu']-a['mu'],.15 if n==47 else .10,'traction')
        rec=dict(index=i,block=int(cfg[p]['block']),seed=int(cfg[p]['seed']))
        for key,value in [('P',a),('Q',b)]:
            for name,num in value.items():rec[key+'_'+name]=num
        da,dbb,dw=[b[k]-a[k]if a[k]!=''and b[k]!=''else ''for k in ('A','B','w')]
        yes=bool(a['clear']and b['clear']and dw!=''and da>0 and dbb<0)
        if yes:require(dw>0,'crossing')
        rec.update(delta_A=da,delta_B=dbb,delta_w=dw,primary=int(yes),secondary=int(yes and dw>=.075))
        rows.append(rec)
    save45(str(n)+'_traction.csv',rows)
    print(n,'checked',count,'peaks','max error',error)
    print(n,'criteria, worst P Q and equal P Q',[(k,sum(q[k]for q in rows))for k in ('primary','secondary','P_worst_R','Q_worst_R','P_equal_R','Q_equal_R')])
    for k in ('delta_A','delta_B','delta_w','P_w','Q_w'):
        v=[r[k]for r in rows if r[k]!='']
        if v:print(n,k,len(v),min(v),median(v),max(v))
if __name__=='__main__':
    import sys
    run(47)
    if '--early'not in sys.argv:run(48)
