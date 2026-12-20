"""Score two-second histories and bound the retained post-endpoint chords."""
from motion24 import *
import peak21 as gpu
import hist21
from report21 import CELLS
from collections import Counter
def metadata(partial=False):
    src=jread(LIVE/'lock.json')
    out={}
    for job in src['jobs']:
        meta=LIVE/'runs'/job['trial']/'meta.json'
        if not meta.exists()and partial:continue
        r=jread(meta)
        assert all(r[k]==x for k,x in job.items())
        out[r['arm'],r['case'],r['body'],r['law']]=r
    return out
def retrieve(r,tail=True,nloads=4):
    path=LIVE/'runs'/r['trial']/'loads.npz'
    assert sha(path)==r['load_sha']
    with np.load(path)as a:
        x=filt(a['wrench'][:,:,:nloads],r['us'])
        assert len(x)==int(r['rows']) and np.isfinite(x).all()
        if not tail:return x
        ti=a['tail_step'];u=a['tail_load'];eps=a['tail_pad']
        if len(ti):
            assert ti[0]==len(x)-1 and abs(x[-1,:,:4]-u[0]).max()<1e-8
            assert np.diff(ti).min()>0 and len(eps)==len(ti)-1
    return x,ti,u,eps
def tails24(d,w,rec):
    n=len(rec)
    z,vel,f,nn=boundary(d)
    assert max(np.r_[1/d['A'],abs(f).max(axis=0)*[1,1,np.sqrt(3.)]]/L)<1.
    err=gpu.chord(f,nn)
    lens=[len(p[0])for p in w]
    pads=[]
    for (time,values,amp),main in zip(w,rec):
        if len(time):
            t=values.copy()
            if int(main['shaft'])<3:t[:,1]*=-1
            pads.append(t)
    ms=0.
    if pads:
        concat=np.ascontiguousarray(np.vstack(pads));concat[:,0]/=d['A'];concat[:,3]*=np.sqrt(3.)
        y,I,ms=gpu.run_kernel(concat,f)
        add=np.hypot(abs(concat[:,1])*err[0]+abs(concat[:,2])*err[1],abs(concat[:,3])*err[2])+1e-7
        assert np.isfinite(add+y).all()
    i=0
    for main,(ti,val,amp)in zip(rec,w):
        lo,hi=main['peak'],main['upper']
        at=main['step'];pad=0.
        if len(ti):
            s=slice(i,i+len(ti));i+=len(ti)
            x=y[s];hi0=x+add[s]
            t=int(np.argmax(x))
            if x[t]>lo:lo=float(x[t]);at=int(ti[t])+1
            hi=max(float(np.max(np.maximum(hi0[1:],hi0[:-1])+amp)),hi)
            pad=float(amp.max(initial=0.))
        main.update(observed_lo=lo,observed_hi=hi,observed_at=at,tail_pad=pad)
    return dict(late_nodes=sum(lens),late_visits=sum(lens)*len(f),late_ms=ms)
def group24(M,arm,source,targets,late=True):
    # All cases with 2 s available are calculated, regardless of qualification.
    keys=sorted(k for k,r in M.items()if k[0]==arm and k[2]==source and r['two_seconds'])
    with ThreadPoolExecutor(max_workers=6)as th:
        data=list(th.map(retrieve,[M[k] for k in keys]))
    hist={k[1:]:v[0] for k,v in zip(keys,data)}
    tag={k[1:]:M[k]['load_sha']for k in keys}
    tail={k[1:]:v[1:]for k,v in zip(keys,data)}
    rows=[];stats=[]
    for j in REGIONS:
        ids,X=hist21.matrix21(hist,source,j)
        for dest in targets:
            d=fixed(dest,j)
            p,cost=gpu.collect(d,ids,X,dest,source,j,0.,case_sha=tag)
            for r in p:
                r['arm']=arm
                del r['sigma']
                r.update(valid_dynamics=int(M[arm,r['case'],source,r['law']]['comparable']))
            if late and dest==source:
                w=[]
                for case,law,shaft in ids:
                    a,b,c=tail[case,source,law]
                    i=list(NAMES).index(shaft)
                    w.append((a,b[:,i,:],c[:,i]))
                stat=tails24(d,w,p)
            else:
                stat=dict(late_nodes=0,late_visits=0,late_ms=0.)
                for r in p:r.update(observed_lo='',observed_hi='',observed_at='',tail_pad='')
            print(arm,source,dest,j,cost['series'],'%.2fs, %.4g gap'%(cost['wall_s'],cost['final_gap']),flush=True)
            rows.extend(p);stats.append(dict(arm=arm,**cost,**stat))
    return rows,stats
def work(quick=False):
    t=time.perf_counter()
    M=metadata(quick)
    if quick:M={k:v for k,v in M.items()if k[1]in ('P01','Q01','W01')}
    rows=[];stats=[]
    with Meter('24_quick'if quick else '24_replay',.28)as meter:
        gpu.run_kernel(np.ones((2,4)),np.ones((5,3)))
        for a in ('N','K')if not quick else ('N',):
            for src in BODIES:
                meter.stage='own_and_swapped_'+a+'_'+src
                targets=[src] if quick else (['S15','C','S5'] if src=='S15' else ['C','S15'])
                out,q=group24(M,a,src,targets)
                rows+=out;stats+=q
                if not quick:
                    csvout('24_peaks.csv',rows);csvout('24_cost.csv',stats)
    print('total',len(rows),sum(g['visits']+g['late_visits']for g in stats),round(time.perf_counter()-t,2))
    if quick:
        for r in rows:
            if r['case']=='P01'and r['law']=='disk':
                print(r['body'],r['shaft'],'%.3f  observed interval %.3f–%.3f'%(r['peak'],r['observed_lo'],r['observed_hi']))
if __name__=='__main__':work('--quick'in sys.argv)
