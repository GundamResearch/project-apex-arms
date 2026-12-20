"""Postprocessing for the independent absolute-clearance motion cohort."""
from study25 import *
import post24
import outcome24
import contact24
import path_audit as pa
from scipy.spatial import cKDTree
import argparse
def loadmeta():
    data=jread(DATA25/'lock.json');tab={}
    for j in data['jobs']:
        r=jread(DATA25/'runs'/j['trial']/'meta.json')
        assert all(r[k]==v for k,v in j.items())
        tab[r['arm'],r['case'],r['body'],r['law']]=r
    return tab
def recover(r):
    path=DATA25/'runs'/r['trial']/'loads.npz'
    assert sha(path)==r['load_sha']
    with np.load(path)as f:
        x=filt(f['wrench'][:,:,:4],r['us'])
        ti=f['tail_step'];y=f['tail_load'];eps=f['tail_pad']
        assert len(x)==int(r['rows'])
        if len(ti):
            assert ti[0]==len(x)-1 and abs(x[-1]-y[0]).max()<1e-8
    return x,ti,y,eps
def score25():
    M=loadmeta();rows=[];stats=[]
    # Use the same tested endpoint and tail scorer, changing only the lookup functions.
    post24.fixed=fixed25
    post24.retrieve=recover
    t=time.perf_counter()
    with Meter('25b_field',.4)as m:
        post24.gpu.run_kernel(np.ones((10,4)),np.ones((2,3)))
        for arm,body in itertools.product(('K','U'),DESIGNS):
            m.stage=arm+'_'+body
            subset={k:r for k,r in M.items()if k[0]==arm and k[2]==body and r['two_seconds']}
            if not subset:continue
            targets=list(DESIGNS)if body=='S15'else [body]
            sub,q=post24.group24(M,arm,body,targets)
            rows.extend(sub);stats.extend(q)
            csvout('25b_peaks.csv',rows);csvout('25b_cost.csv',stats)
    print('Scored',len(rows),'series in',time.perf_counter()-t)
def repairs25():
    M=loadmeta();rows=[];disk=[]
    kkt=contact24.kkt;kkt.OUT=DATA25;kkt.readj=contact24.meta
    for q in M.values():
        path=DATA25/'runs'/q['trial']
        assert sha(path/'trace.npz')==q['trace_sha']and sha(path/'loads.npz')==q['load_sha']
        assert dig(gzip.decompress(path25(q['stem']).read_bytes()))==q['source_sha']
        assert dig(gzip.decompress((path/'bins.csv.gz').read_bytes()))==q['bins_sha']
        if q['repairs']:rows+=kkt.trial(('runs',q['trial']))
        if q['law']=='disk':
            r=csvin(path/'disk.csv')[0]
            assert int(r['nonconv'])==0 and float(r['relative_residual'])<=float(r['tol'])*(1+1e-8)
            disk.append(dict(trial=q['trial'],**r))
    assert len(rows)==sum(r['repairs']for r in M.values())and all(x['full']for x in rows)
    if rows:
        assert max(q['bvls']for q in rows)<1e-9
        csvout('25b_contact_repairs.csv',rows)
    csvout('25b_disk.csv',disk)
    print(len(rows),'box events',len(disk),'disk audits')
@lru_cache(None)
def polar25(body,j):
    v=[]
    for pair in fixed25(body,j)['sec']:
        q=pair[0];o=q.c[len(q.c)//2]
        n=32768
        z=q.grid(n,0)[0]
        assert np.max(np.maximum(abs(z.real),abs(z.imag)))<220.
        ang=np.unwrap(np.angle(z-o))
        assert np.all(np.diff(ang)>0.)and ang[-1]<ang[0]+2*np.pi
        # Radius sign from intersections with the chords of a star-shaped polygon.
        pad=float(np.pi/n*sum(abs(q.k*q.c)))
        v.append((o,z,ang,pad))
    return v
def signed25(body,j,w):
    inside=np.zeros(len(w),dtype=bool)
    secure=np.zeros(len(w),dtype=bool)
    near=np.inf
    nearest=0;delta=0.
    tree=cKDTree(xy(w))
    for center,z,angle,pad in polar25(body,j):
        u=w-center
        a=(np.angle(u)-angle[0])%(2*np.pi)+angle[0]
        ix=np.searchsorted(angle,a,side='right')-1
        d=z[(ix+1)%len(z)]-z[ix]
        s=cross(d,w-z[ix])/abs(d)
        # Filled silhouette. A point inside the cavity is still a route conflict.
        inside|=s>0.
        dist,k=tree.query(xy(z))
        pick=int(dist.argmin())
        if dist[pick]-pad<near:near=dist[pick]-pad;nearest=int(k[pick]);delta=pad
    return inside,near,nearest,delta
def paths_one(args):
    q,arc=args
    d=DATA25/'runs'/q['trial'];src=path25(q['stem']).parent
    out=DATA25/'paths'/(q['trial']+f'_{arc}.json')
    if out.exists():
        h=jread(out)
        assert q['trace_sha']==h[0]['trace'] and h[0]['script']==sha(__file__)
        return h
    assert q['trace_sha']==sha(d/'trace.npz')
    js,z,ids,hit,a,wires=pa.capture((src,d),arc,False)
    err=abs(a[:,:,1]/a[:,:,0]-1.).max()
    assert abs(a[:,:,2:4]).max()<2e-9
    h=hit[(hit[:,5:7].min(1)>.030)&(np.max(abs(hit[:,3:5]),axis=1)<=.235)]
    rows=[]
    for idx,j in [(0,5),(1,3)]:
        g=h[h[:,2].astype(int)%3==idx]
        tw=z['time'][g[:,0].astype(int)]
        for window in (2,10):
            sub=g[tw<=window+1e-10]
            t=sub[:,0].astype(int)
            u=(sub[:,3]+1j*np.where(sub[:,2]>=3,-sub[:,4],sub[:,4]))*1000
            inside,gap,pick,pad=signed25(q['body'],j,u)
            rows.append(dict(arm=q['arm'],case=q['case'],body=q['body'],trial=q['trial'],law=q['law'],arc=arc,
              window=window,region=REGIONS[j],frames=int(np.sum(z['time']<=window+1e-10)),crossings=len(t),
              hit_points=int(inside.sum()),hit_frames=len(np.unique(t[inside])),unsigned_lower=gap,pad=pad,
              closest=ids[int(sub[pick,1])],at=z['time'][t[pick]],
              clear=int(not inside.any()and gap>0.),reached=int(q['two_seconds']if window==2 else q['complete']),
              arc_error=err,trace=q['trace_sha'],script=sha(__file__)))
    djson(out,rows)
    return rows
def paths25(workers):
    M=loadmeta();(DATA25/'paths').mkdir(exist_ok=True)
    opts=[(r,arc)for r in M.values()for arc in (48,96)if arc==48 or r['arm']=='U']
    out=[];t=time.perf_counter()
    with Meter('25b_paths',.5)as m,ThreadPoolExecutor(workers)as pool:
        m.stage='signed clearance'
        for i,rows in enumerate(pool.map(paths_one,opts),1):
            out.extend(rows)
            if i%48==0:print(i,'of',len(opts),'elapsed',round(time.perf_counter()-t,2),flush=True)
    csvout('25b_paths.csv',out)
    for b in DESIGNS:
        group=[r for r in out if r['body']==b and r['arc']==48 and r['window']==2]
        print(b,len(group),'clear',sum(r['clear']for r in group),'hits',sum(r['hit_points']for r in group),
              'min gap',min(r['unsigned_lower']for r in group))
def rekey(A,M,b):
    # Reuse the exact same raw eligibility and peak code used for study 24.
    out={};sel={}
    for k,r in M.items():
        a,c,h,l=k
        if h in ('S15',b):sel[a,c,('C'if h==b else h),l]=r
    for k,r in A.items():
        a,c,h,x,l,j=k
        if h not in ('S15',b)or x not in ('S15',b):continue
        out[a,c,('C'if h==b else h),('C'if x==b else x),l,j]=r
    return out,sel
def summarize25():
    M=loadmeta();A=outcome24.group(csvin('25b_peaks.csv'))
    paths=csvin('25b_paths.csv')
    tab={(r['arm'],r['case'],r['body'],r['law'],r['region'],int(r['window']),int(r['arc'])):r for r in paths}
    rec=[];pairs=[];cells=[]
    for arm,b in itertools.product(('K','U'),DESIGNS[1:]):
        agg,m=rekey(A,M,b)
        for src in ('own','S15'):
            rows=[]
            for r in settings25():
                if arm=='U' and not r['extra']:continue
                case=r['case']
                z,cp=outcome24.classify(agg,m,arm,case,src)
                z['design']=b;z['group']='absolute';z['block']=r['block']
                for c in cp:c['design']=b;c['group']='absolute'
                cells.extend(cp)
                for h in (2,10):
                    for name,body in [('test',b),('base','S15')]:
                        grp=[tab[arm,case,body,l,region,h,48]for region,l in outcome24.CELLS]
                        z[f'clear_{name}{h}']=int(all(int(v['clear'])and int(v['reached'])for v in grp))
                        z[f'min_gap_{name}{h}']=min(float(q['unsigned_lower'])for q in grp)if z[f'clear_{name}{h}']else''
                z['joint2']=int(z['pass4']and z['clear_test2'])
                z['joint10']=int(z['full4']and z['clear_test10']and z['motion_C']and z['motion_S'])
                rows.append(z);pairs.append(z)
            rr=outcome24.stats24(rows);rr['body']=b
            rr['clear2']=sum(z['clear_test2']for z in rows)
            rr['clear10']=sum(z['clear_test10']for z in rows)
            rr['joint2']=sum(z['joint2']for z in rows);rr['joint10']=sum(z['joint10']for z in rows)
            if src!='own':
                for k in list(rr)[list(rr).index('full_S'):]:
                    if k!='body':rr[k]=''
            print(b,arm,src,rr['pass4'],'/',rr['n'],'clear',rr['clear2'],'joint',rr['joint2'],
                  'long matched',rr['matched'],'long lower+clear',rr['joint10'],'worst median',rr['median_worst'])
            rec.append(rr)
    csvout('25b_cells.csv',cells);csvout('25b_pairs.csv',pairs);csvout('25b_summary.csv',rec)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['score','paths','summarize','audit']);p.add_argument('--jobs',type=int,default=9)
    a=p.parse_args()
    if a.task=='paths':paths25(a.jobs)
    elif a.task=='audit':repairs25()
    elif a.task=='score':score25()
    else:summarize25()
