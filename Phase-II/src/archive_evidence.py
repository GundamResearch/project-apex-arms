"""Extract minimal endpoint records for the portable APEX review from frozen arrays.
Only reads completed branches. No fitting, stochastic simulation or use of the scoring modules.
"""
from io_apex import ROOT,OUT,INPUT,get,put,sha,dump
import os,sys,numpy as np,pandas as pd
from pathlib import Path
from itertools import product
from contextlib import contextmanager
from time import perf_counter
W=OUT/'ecosystem/worlds'
DEST=OUT/'release/observations'
SRC={}
@contextmanager
def recorded(f,sig=None,bio='sha'):
    h=get(f.with_suffix('.json'))
    assert h[bio]==sha(f),f
    if sig:assert h['design']==sig,(h['design'],sig,f)
    key=f.relative_to(ROOT).as_posix()
    SRC[key]=dict(path=key,bytes=f.stat().st_size,sha256=h[bio])
    with np.load(f,allow_pickle=False) as z:
        yield z,h
def save(key,list_of_frames):
    x=pd.concat(list_of_frames,ignore_index=True)
    f=DEST/(key+'.csv.gz')
    x.to_csv(f,index=False,lineterminator='\n',compression=dict(method='gzip',compresslevel=5,mtime=0))
    print(key,len(x),round(f.stat().st_size/1e6,3),len(SRC),round(perf_counter()-START,1),flush=True)
def plan(path,book='plan'):
    f=path/(book+'.json')
    return get(f),sha(f)
def years():
    path=OUT/'supported_years'
    rows=[]
    for i in range(20):
        for r in range(32):
            with recorded(path/f'age_{i:02d}_{r:03d}.npz',bio='hash') as (z,h):
                a=z['totals'];s=z['block'];e=z['history']
                assert h['through']==132 and a.shape[0]==132
                assert (e[:,-1,0]==s[:,5]).all() and (np.diff((s[:,5]>0).astype(int))<=0).all()
                assert s[:,0].sum()==a[:,0].sum()+int(s[-1,5]==0)
                # Keep 12 half-Myr bins of sufficient statistics for each replicate.
                rows.append(pd.DataFrame(dict(case=i,rep=r,last=range(120,132),n=s[-12:,5],active=a[-12:,0].astype('i8'),
                      log_mass_sum=a[-12:,2],ratio_sum=a[-12:,5],worked=s[:,0].sum(),adults=a[:,1].sum())))
    save('BR',rows)
def regional():
    for tag,sub in [('BP8','swept/repeat'),('BP9','swept/feedback'),('BK','branches')]:
        p=W/sub;b,sig=plan(p);cols=b['columns'];d=b['rep']
        rows=[]
        for f in sorted(p.glob('p[0-9]*.npz')):
            with recorded(f,sig) as (z,h):
                a=z['adult'];terminal=z['terminal'].sum(axis=1)
                assert len(a)==len(h['cells'])*d and a.shape[1]==len(cols)
                assert (terminal>=0).all()
                for k,i in enumerate(h['cells']):
                    cell=b['cells'][i];g=cell['label']
                    if tag=='BK' and not (g['branch']=='all' or (g['branch']=='base' and g['guild']=='HR')):continue
                    assert i==cell['cell']
                    sl=slice(k*d,(k+1)*d)
                    out=dict(cell=i,rep=np.arange(d),end=terminal[sl,0].astype(int))
                    if tag=='BK':
                        out.update({v:g[v] for v in ['food','regime','guild','branch']})
                        out['seed']=np.arange(d)+cell['first']['seed']
                        out['rival_end']=terminal[sl,1].astype(int)
                        out['small_end']=terminal[sl,2].astype(int);out['large_end']=terminal[sl,3].astype(int)
                        keep=['focal.'+c for c in ('n','kg_body','L','A','G','learn','retain','head','hind','neck','nflex','tail','depth','caudal',
                             'crown','girth','curve','arc','coat','loft','sight','scent','prefer','persist','detour','social','carrion')]
                        keep+=['rival.'+c for c in ('n','kg_body','prefer','detour','carrion')]
                        keep+=[t+'.'+c for t in ['grazer','browser'] for c in ('n','kg_body','armor','vigil','escape','diet')]
                        out['absolute']=z['derived'][sl,1]
                    else:
                        keep=['focal.n','focal.L','focal.A','focal.G']
                        out.update(arm=g['arm'],setting=g['id'],seed=np.arange(d)+h['start'])
                    for name in keep:out[name]=a[sl,cols.index(name)]
                    rows.append(pd.DataFrame(out))
        save(tag,rows)
def comparisons():
    for sub,code in [('interference','CC'),('evasion','CH')]:
        for tag in ['main','stress']:
            p=W/sub/tag;plan0,sig=plan(p,'design');b=plan0['width'];rows=[]
            for j,c in enumerate(plan0['cells']):
                for off in range(0,plan0['n'],b):
                    t=dict(cell=j,setting=c['name'],rep=off+np.arange(b))
                    for a in plan0['policies']:
                        for v in plan0['access' if code=='CC' else 'links']:
                            f=f'r{j:02d}_{v}_{a}_{off:04d}' if code=='CC' else f's{j:02d}_{a}_{v}_{off:04d}'
                            key=a+'_'+v
                            with recorded(p/(f+'.npz'),sig) as (z,h):
                                assert h['key']==off and h['cell']==j and h['n']==b
                                assert t.setdefault('seed',h['seed'])==h['seed']
                                end=z['terminal'].sum(1)[:,0]
                                t[key]=end.astype(int)
                                if code=='CH':
                                    np.testing.assert_array_equal(end>0,z['out_persistence']>0)
                                    q=z['evo'][:,2]
                                    assert q.shape==(b,2,13)
                                    np.testing.assert_allclose(q[:,:,:3].sum(-1),q[:,:,8],atol=3.e-12)
                                    for k,label in enumerate(['X','W','V']):
                                        t[key+'_'+label]=q[:,:,k].mean(1)
                    t['seed']=np.arange(b)+t['seed']
                    rows.append(pd.DataFrame(t))
            save(code+'_'+tag,rows)
def swaps():
    p=W/'home/portable/precision';d,sig=plan(p);rows=[];n=d['width']
    for off in range(0,2*d['pairs'],n):
        with recorded(p/f'p{off:05d}_pre.npz',sig) as (z,h):
            cnt=z['census'][:,:,0].sum(1)
            t=dict(direction=np.tile([0,1],n//2),pair=(off+np.arange(n))//2,count=cnt.astype(int),seed=h['key']+np.arange(n))
            keep=(cnt>=6)&(cnt[np.arange(n)^1]>=6);np.testing.assert_array_equal(z['used'],keep)
        for idx,c in enumerate(d['conditions']):
            with recorded(p/f'p{off:05d}_c{idx:03d}.npz',sig) as (z,h):
                assert h['first']==off and h['cell']==idx
                assert (z['start'][:,0]==keep*6).all()
                t[c['policy']+'_'+['home','foreign','naive'][idx%3]]=z['terminal'][:,0].astype(int)
        rows.append(pd.DataFrame(t))
    save('BQ',rows)
def routes():
    main=W/'exchange/circulation';rows=[]
    for p in sorted(main.iterdir()):
        if not (p/'plan.json').is_file() or p.name=='scale':continue
        d,sig=plan(p);n=d['width']
        with np.load(p/'blocks.npz',allow_pickle=False) as q:
            check=q['response'][...,1].reshape(3,2,2,-1);ok=np.repeat(q['eligible'],2)
        for off in range(0,2*d['attempts'],n):
            with recorded(p/f'z{off:04d}_-1.npz',sig) as (z,h):
                cnt=z['last'][:,:,:,0].sum(2)
                yes=(cnt>=6).reshape(2,-1,2).all(axis=(0,2)).repeat(2)
                assert (yes==z['valid']).all() and (yes==ok[off:off+n]).all()
                t=dict(setting=p.name,direction=np.tile([0,1],n//2),pair=(off+np.arange(n))//2,
                       first0=cnt[0].astype(int),first1=cnt[1].astype(int),seed=z['seed'])
            for j,cell in enumerate(d['cells']):
                with recorded(p/f'z{off:04d}_{j:02d}.npz',sig) as (z,h):
                    x=z['count'][:,:,0]
                    assert x.shape==(n,133) and (x[:,0]==6*yes).all() and (x[:,-1]==z['last'][:,:,0].sum(1)).all()
                    assert (np.diff((x>0).astype(int),axis=1)<=0).all()
                    i,r,v=[cell[k] for k in 'DRF']
                    assert ((x[:,-1]>0)==check[i,r,v,off:off+n]).all()
                    t[f'd{i}r{r}f{v}']=x[:,-1].astype(int)
            rows.append(pd.DataFrame(t))
    save('CT',rows)
def run():
    global START
    START=perf_counter()
    DEST.mkdir(parents=True,exist_ok=True)
    for func in [years,regional,swaps,routes,comparisons]:
        if len(sys.argv)==1 or func.__name__ in sys.argv:
            SRC.clear()
            func()
            dump(DEST/('provenance_'+func.__name__+'.csv'),list(SRC.values()))
if __name__=='__main__':run()
