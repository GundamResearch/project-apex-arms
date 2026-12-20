"""Paired randomized quadratures of a frozen four-form dental ablation."""
from common import *
import jaw_joint as jj,final_cross as fc
from monitor import Meter
from scipy.stats import t as student
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import brentq
import argparse,math
OUT=RES/'microeffect'
KEYS=['H0','arm','teeth','T2']
CAPS=[1.01,1.02,1.05,1.10,None]
SEEDS=list(range(933701,933829))
def design():
    h=fc.heads()
    assert readj(RES/'joint_check/selection.json')['selected']=={'RC3B-T2':'RC3B-H0'}
    q0=h['H0'];x=h['T2']
    assert np.array_equal(np.flatnonzero(x!=q0),np.arange(23,27))
    arm=q0.copy();arm[23:25]=x[23:25]
    teeth=q0.copy();teeth[25:27]=x[25:27]
    V=np.stack([q0,arm,teeth,x])
    g,valid,stats=jj.query(V.T)
    assert valid.all()
    radii=np.array([jj.geometry(v)['radius']for v in V])
    obj=dict(seeds=SEEDS,bits=13,blocks=len(SEEDS),cap=CAPS,keys=KEYS,radii=radii.tolist(),genes=V.tolist(),rate=stats[:,1].tolist(),
             code=sha(Path(__file__)),scope=sha(ROOT/'docs/微效应复测.md'),base=sha(RES/'joint_check/jaw_summary.json'),source={k:sha(ROOT/'src'/k)for k in ('jaw_audit.py','jaw_joint.py','final_cross.py')})
    if (OUT/'protocol.json').exists():assert readj(OUT/'protocol.json')==obj
    else:writej(OUT/'protocol.json',obj);checkpoint('microeffect_lock',sha=sha(OUT/'protocol.json'))
    return V,radii
def sample(args):
    V,seed=args
    p=OUT/(str(seed)+'.npz')
    if p.exists():
        with np.load(p)as data:
            assert data['force_ratio'].shape==(4,8192)
        return p.name
    u,ok,h=jj.ensemble([seed],13)
    ratio=[];task=[];opened=[]
    for i,v in enumerate(V):
        force=h if not i else jj.raw_cpu(v,u)
        assert np.isfinite(force).all() and force.min()>=0
        opened.append(np.all(force>0,axis=1))
        x=np.divide(force,h,where=h>0,out=np.zeros_like(h))
        y=x.min(1);col=x.argmin(1);y[~ok]=np.nan;col[~ok]=255
        ratio.append(y);task.append(col.astype('u1'))
    with p.with_suffix('.part').open('wb')as file:
        np.savez_compressed(file,parameters_sha256=hashlib.sha256(u.tobytes()).hexdigest(),force_ratio=ratio,worst=task,open=opened)
    p.with_suffix('.part').replace(p);return p.name
def stats(v):
    m=v.mean();err=v.std(ddof=1)/math.sqrt(len(v));d=student.ppf(.975,len(v)-1)*err
    return dict(mean=m,se=err,lo=m-d,hi=m+d,min_block=v.min(),max_block=v.max(),above=int((v>1.).sum()),positive=int((v>0.).sum()))
def analyze(V,radii):
    traces=[];n=[];both=base=other=neither=0;rows=[]
    for seed in SEEDS:
        with np.load(OUT/(str(seed)+'.npz'))as z:
            ok=z['open'][0];b=z['open'][3]
            x=z['force_ratio'][:,ok]/np.maximum(1.,radii**2)[:,None]
            assert np.isfinite(x).all() and (x[0]==1.).all() and np.array_equal(x>0.,z['open'][:,ok])
            both+=np.sum(ok&b);base+=np.sum(ok&~b);other+=np.sum(~ok&b);neither+=np.sum(~ok&~b)
            n.append(int(ok.sum()));traces.append(x)
            for j,k in enumerate(KEYS):
                rows.append(dict(seed=seed,key=k,n=n[-1],invalid=np.sum(x[j]==0.),positive=np.sum(x[j]>1.+1.e-10),gain5=np.sum(x[j]>1.05),
                    loss5=np.sum(x[j]<.95),**{'cap'+str(i):np.minimum(x[j],c).mean() if c else x[j].mean() for i,c in enumerate(CAPS)}))
    table(OUT/'blocks.csv',rows)
    full=np.concatenate(traces,axis=1)
    effects=[];values=[]
    for i,cap in enumerate(CAPS):
        a=np.array([r['cap'+str(i)]for r in rows]).reshape(-1,4).T
        for key,y,r in zip(KEYS,a,full):
            values.append(dict(key=key,cap=cap,pooled=np.minimum(r,cap).mean() if cap else r.mean(),**stats(y)))
        b,x,y,z=a
        arm=.5*((x-b)+(z-y));teeth=.5*((y-b)+(z-x));interaction=z-x-y+b
        assert abs(arm+teeth-(z-b)).max()<1.e-12
        for key,row in [('change',z-b),('arm',arm),('teeth',teeth),('interaction',interaction),('teeth_given_arm',z-x),('arm_given_teeth',z-y)]:
            effects.append(dict(key=key,cap=cap,**stats(row)))
    table(OUT/'means.csv',values);table(OUT/'effects.csv',effects)
    x=full[-1];raw=np.minimum(x,1.10)
    def f(c):return np.minimum(x,c).mean()-1.
    cap=brentq(f,1.,1.1,xtol=1.e-14)if f(1.1)>=0. else None
    out=dict(samples=8192*128,comparisons=len(x),both=both,base_only=base,t2_only=other,neither=neither,
        n_forces=4*128*8192*18,cap_break_even=cap,conditional=raw[raw>0].mean(),invalid=base/len(x),
        invalid_break_even=1-1./raw[raw>0].mean(),positive=(x>1.+1.e-10).mean(),gain5=(x>1.05).mean(),loss5=(x<.95).mean(),
        max_ratio=x.max(),max_gain=np.maximum(raw-1.,0.).mean(),mean_loss=np.maximum(1.-raw,0.).mean(),
        p10=np.quantile(x,.10),median=np.median(x),p90=np.quantile(x,.90),main=next(v for v in values if v['key']=='T2' and v['cap']==1.1))
    assert both+base+other+neither==8192*128 and sum(n)==both+base
    return out
def main(nthreads):
    t=time.perf_counter();V,radii=design()
    with Meter('microeffect',.4) as mon,ThreadPoolExecutor(nthreads) as pool:
        mon.stage='quadrature'
        for i,s in enumerate(pool.map(sample,[(V,seed)for seed in SEEDS])):
            if (i+1)%16==0:checkpoint('microeffect_block',n=i+1);print(i+1,s,round(time.perf_counter()-t,2),flush=True)
        mon.stage='attribution'
        r=analyze(V,radii)
    r['seconds']=time.perf_counter()-t
    writej(OUT/'summary.json',r);print(r);checkpoint('microeffect',samples=r['samples'],n_forces=r['n_forces'],seconds=r['seconds'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=4)
    main(p.parse_args().threads)
