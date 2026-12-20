"""Validate the minimax selection, the clearance gate and the two-drive tests."""
from check_transfer45 import *
def getmeta(n):
    study=n
    """Recompute operational qualification from exported trajectory summaries."""
    f=DATA/('live'+str(n))/'runs.csv'
    rows=read(f if f.exists()else str(n)+'_runs.csv')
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
    require(len(db)=={40:768,46:128,47:384}[study],'expected integrations')
    return db


def select():
    rows=[]
    for q in read('45_train.csv'):
        if q['eligible']!='1':continue
        b=q['body']
        n=25 if b in ('C','T25','R25')else 27 if b.endswith('27')else 31
        r=[z for z in read(f'{n}b_paths.csv')if z['body']==b and z['arc']=='48'and z['window']=='2']
        require(len(r)==160,'past clearance records')
        nohit=sum(int(z['clear'])for z in r)
        rows.append(dict(body=b,study=n,observations=len(r),clear=nohit,
               min_gap=min(float(z['unsigned_lower'])for z in r),eligible=int(nohit==len(r)),worst=float(q['worst'])))
    choice=min((r['worst'],r['body']) for r in rows if r['eligible'])[1]
    require(choice=='R25','gate')
    save45('46_screen.csv',rows)
    return choice
def run(n):
    meta=getmeta(n);cases=sorted(set(k[1]for k in meta))
    if n==46:
        other=getmeta(40)
        for k,v in other.items():
            if k[0]in 'KV' and k[2]=='S15':meta[k]=v
    else:
        current={r['seed']for r in read('47_settings.csv' if not (DATA/'live47').exists()else'live47/settings.csv')}
        for i in (24,25,27,31,33,40):
            old={r.get('seed')for r in read(f'{i}_settings.csv' if not (DATA/f'live{i}').exists()else f'live{i}/settings.csv')}
            require(not old&current,'seed reuse')
    bodies=('C',) if n==46 else ('R25','X31')
    require(len(cases)==32 and set(meta)==set(itertools.product('KV',cases,('S15',)+bodies,('box','disk'))),'paired jobs')
    def records():
        it=read(f'{n}_peaks.csv')
        if n==46:it=itertools.chain(it,(r for r in read('40_peaks.csv')if r['body']=='S15'and r['arm']in 'KV'and r['window']=='2'))
        for r in it:
            q=meta[r['arm'],r['case'],r['body'],r['law']]
            require(q['row']['load_sha']==r['load_sha']and q['row']['filtered_sha']==r['full_sha'],'peak lineage')
            require(q['short' if r['window']=='2'else 'valid']and int(r['step'])in range(1,int(r['window'])*20000+1),'availability')
            yield r
    db,count,err=collapse(records(),'d')
    paths=defaultdict(list)
    for r in read(f'{n}_paths.csv'):
        if r['arc']!='48':continue
        d=float(r['unsigned_lower']);h=int(r['hit_points'])
        require((d>0 and not h)==bool(int(r['clear'])),'gap')
        paths[r['arm'],r['case'],r['body'],int(r['window'])].append((d,int(r['clear'])))
    rows=[];sums=[];joint=[]
    for b in bodies:
        by={}
        for a,w in [('K',2),('V',2)]+([('K',10)]if n==47 else []):
            group=[]
            for c in cases:
                x=values(db,a,5,w,'S15','S15',c);y=values(db,a,5,w,b,b,c)
                ok=all(z is not None for z in x+y)
                require(ok==all(meta[a,c,bb,l]['short'if w==2 else'valid']for bb in ('S15',b)for l in ('box','disk')),'matched flow')
                p=paths[a,c,b,w]
                require(len(p)==4,'clearance')
                fit=metrics(x,y)if ok else {k:''for k in metrics([1.]*4,[1.]*4)}
                q=dict(arm=a,body=b,case=c,block=meta[a,c,b,'disk']['block'],window=w,observed=int(ok),
                   min_gap=min(t[0]for t in p),clear=int(all(t[1]for t in p)),**fit)
                q['met']=int(ok and q['clear']and q['lower'])
                q['joint']=int(q['met']and q['safe'])
                rows.append(q);group.append(q);by[a,w,c]=q
            g=[r for r in group if r['observed']]
            sums.append(dict(arm=a,body=b,window=w,n=32,pairs=len(g),lower=sum(r['lower']for r in g),
               safe=sum(r['safe']for r in g),clear=sum(r['clear']for r in g),met=sum(r['met']for r in g),joint=sum(r['joint']for r in g),
               median_ratio=median(r['whole']for r in g)if g else '',median_thigh=median(r['thigh']for r in g)if g else '',
               median_shank=median(r['shank']for r in g)if g else '',worst=max(r['worst']for r in g)if g else '',
               min_gap=min(r['min_gap']for r in g)if g else '',checked=count,error=err))
        for c in cases:
            k,v=by['K',2,c],by['V',2,c]
            joint.append(dict(body=b,case=c,block=k['block'],paired=k['observed']*v['observed'],
                 both_raw=int(bool(k['lower']and v['lower'])),both=k['met']*v['met'],both_screen=k['joint']*v['joint'],
                 K=k['met'],V=v['met'],worst=max(k['worst'],v['worst'])if k['observed']and v['observed']else ''))
        sub=[r for r in joint if r['body']==b and (n==47 or r['block']>=5)]
        print(n,b,'max paired',len(sub),'observed',sum(x['paired']for x in sub),'eight',sum(x['both_raw']for x in sub),
           'with path',sum(x['both']for x in sub),'with 100',sum(x['both_screen']for x in sub))
    for key,items in [('cases',rows),('both',joint),('summary',sums)]:save45(f'{n}_{key}.csv',items)
    print('PASS',n,'validated',count,'regional peak rows, max error',err)
if __name__=='__main__':
    select()
    if '--select'not in sys.argv:
        run(46)
        if '--early'not in sys.argv:run(47)
