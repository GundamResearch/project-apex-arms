"""Independent recheck from saved arrays, without importing the release checker."""
from io_apex import *
import numpy as np, gzip
D=OUT/'release/arm_audit'
R=OUT/'ecosystem/worlds/branches'
def recheck():
    plan=get(R/'plan.json');z=get(D/'scores.json')
    cells=sorted({int(r['cell']) for r in readcsv(D/'slices.csv')})
    assert len(cells)==24 and [j for j in cells if plan['cells'][j]['label']['branch']=='all']==cells[::2]
    a=[]
    for j in cells:
        f=R/('p%04d.npz'%(j//3));m=get(f.with_suffix('.json'))
        assert sha(f)==m['sha']
        with np.load(f,allow_pickle=False) as raw:
            obs=raw['adult'].reshape(3,128,-1)[m['cells'].index(j)]
            derived=raw['derived'].reshape(3,128,-1)[m['cells'].index(j)]
        y=obs[:,[plan['columns'].index('focal.'+k) for k in ('n','L','arm','mass')]]
        assert np.array_equal(y[:,0],derived[:,0])
        n=np.where(y[:,0]==0,np.nan,y[:,0])
        a.append(np.stack((y[:,1],derived[:,plan['derived'].index('absolute_arm')],y[:,2],y[:,2]+y[:,3]/3,y[:,3]),1)/n[:,None])
    v=np.array(a).reshape((12,2,128,5))
    gap=v[:,0]-v[:,1]
    n=np.isfinite(gap).sum(axis=1)
    assert n[0,0]==128 and n.sum()==7375
    err=[];scales=['L','absolute','log_L','log_absolute','log_mass']
    def chk(v,key):
        target=[z['statistics'][tag][key] for tag in scales]
        e=np.abs(np.array(target)-v)
        assert np.max(e)<1.e-12,(key,v,target)
        err.extend(e.tolist())
    chk(np.nanmean(gap,axis=1).mean(axis=0),'delta')
    chk(np.linalg.norm(np.nanstd(gap,axis=1,ddof=1)/np.sqrt(n),axis=0)/12,'se')
    chk((gap<0).sum((0,1)),'shorter')
    chk(np.nanmedian(gap,axis=(0,1)),'pair_median')
    chk((np.nanmean(gap.reshape(12,2,64,5),axis=2)<0).sum((0,1)),'negative_halves')
    lo=np.array([np.exp(-.65),np.exp(-.65-1.61/3),-.65,-.65-1.61/3,-1.61])
    hi=np.array([np.exp(.84),np.exp(.84+.75/3),.84,.84+.75/3,.75])
    for upper in (0,1):
        for tie in (0,1):
            t=[['lower','tie_low'],['upper','tie_high']][upper][tie]
            x,y=(hi,lo) if upper else (lo,hi)
            u=np.where(np.isnan(v[:,0]),x,v[:,0])-np.where(np.isnan(v[:,1]),y,v[:,1])
            if tie:u[np.isnan(v).all(axis=1)]=0
            chk(u.mean((0,1)),t)
            chk(np.linalg.norm(u.std(1,ddof=1),axis=0)/(np.sqrt(128)*12),t+'_se')
    masks={}
    for i,s in enumerate('-+'):
        for j,b in enumerate('-+'):
            masks[s+b]=int((((gap[:,:,0]>0) if i else (gap[:,:,0]<0))&((gap[:,:,1]>0) if j else (gap[:,:,1]<0))).sum())
    assert masks==z['sign_relative_then_absolute']
    out=dict(slices=len(cells),pairs=1536,numeric_checks=len(err),max_absolute_error=max(err),signs=masks,
        raw_sha=sha(D/'slices.csv'),reference_sha=sha(D/'scores.json'))
    print(out);put(D/'independent.json',out)
if __name__=='__main__':recheck()
