"""Compute and record both resolutions of each contour experiment."""
from torsion21 import *
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse

def file21(b,j,w,stage='fine'):
    return OUT/'fields21'/('%s%d_%04d_%s.npz'%(b,j,round(w*100),stage))
def save(path,d):
    path.parent.mkdir(exist_ok=True,parents=True)
    vals=dict(gs=np.concatenate(d['gs']),lens=[len(g)for g in d['gs']],A=d['A'],c=d['c'],I=d['I'],J=d['J'])
    with path.with_suffix('.part').open('wb')as fp:
        np.savez_compressed(fp,**vals)
    path.with_suffix('.part').replace(path)
def restore(path,sec):
    with np.load(path,allow_pickle=False)as r:
        d=dict(sec=sec,gs=np.split(r['gs'],np.cumsum(r['lens'])[:-1]),
               A=float(r['A']),c=complex(r['c']),I=r['I'],J=float(r['J']))
    A,c,I=props(flat(sec))
    assert abs(A-d['A'])<1e-6 and abs(c-d['c'])<1e-8 and np.allclose(I,d['I'],rtol=1.e-11,atol=1e-6)
    return d
def read21(b,j,w,stage='fine'):
    return restore(file21(b,j,w,stage),sections(b,j,w))
def compare_fields(d1,d2):
    # Fourier interpolation, comparing fields at identical abscissas.
    ns=[3*max(len(u),len(v))for u,v in zip(d1['gs'],d2['gs'])]
    u,v=[boundary(d,ns=ns)[2][:,2]for d in [d1,d2]]
    return dict(delta_J=abs(d1['J']/d2['J']-1),delta_tau=abs(u-v).max()/abs(v).max(),
                delta_abs=abs(u-v).max())
def compute(job):
    b,j,w=job
    sec=sections(b,j,w)
    hs=.16 if w==1.25 else .24 if w<5. else .30
    data=[];ds=[]
    for stage,h in [('coarse',hs*2.),('fine',hs)]:
        t=time.perf_counter()
        d=solve_all(sec,h)
        path=file21(b,j,w,stage)
        save(path,d)
        z,sp,m,nn=boundary(d,mult=8)
        pk=int(abs(m[:,2]).argmax())
        data.append(dict(sigma=w,body=b,region=REGIONS[j],stage=stage,h=h,**d['diag'],
                         tau=abs(m[pk,2]),x=z[pk].real,y=z[pk].imag,
                         sha=sha(path),elapsed=time.perf_counter()-t))
        ds.append(d)
    change=compare_fields(*ds)
    for row in data:row.update(**change)
    return data
def run(workers=6,scope='all'):
    sys.path.insert(0,str(ROOT/'src'))
    from monitor import Meter
    t=time.perf_counter()
    widths=SIGMAS if scope=='all' else [float(w)for w in scope.split(',')]
    jobs=list(itertools.product(widths,'SBL',REGIONS))
    out=[];q='21_grids' if scope=='all' else '21_grids_'+scope.replace(',','_')
    with Meter(q,.31)as meter, ProcessPoolExecutor(max_workers=workers)as pool:
        future={pool.submit(compute,(b,j,w)):(w,b,j)for w,b,j in jobs}
        meter.stage='boundary_solve'
        for k in as_completed(future):
            r=k.result();out.extend(r)
            row=r[-1]
            print(future[k],row['n'],'DeltaT %.3g energy %.3g high freq %.3g elapsed %.2fs'%(
                row['delta_tau'],row['energy_rel'],row['tail'],time.perf_counter()-t),flush=True)
            csvout(q+'_checkpoint.csv',out)
    out.sort(key=lambda r:(r['sigma'],r['body'],r['region'],r['stage']))
    csvout(q+'.csv',out)
    (OUT/(q+'_checkpoint.csv')).unlink(missing_ok=True)
    print('complete',len(out),'elapsed',time.perf_counter()-t,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=5);p.add_argument('--scope',default='all')
    a=p.parse_args();run(a.jobs,a.scope)
