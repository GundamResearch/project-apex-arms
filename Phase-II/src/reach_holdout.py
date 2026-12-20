"""Additional off-grid checks and paired reach inequalities."""
from reach_dense import *
import pandas as pd
def random_check(name):
    # Independent Sobol scramble, distributed about the two movable contact boundaries.
    from scipy.stats import qmc
    seed=7500614
    q=qmc.Sobol(d=2,scramble=True,seed=seed).random_base2(7)
    rng=np.random.default_rng(70759979)
    data=[]
    for i,(s,w) in enumerate(q):
        L=.525+s*1.85;R=.42+w*1.56
        _,a=calc(name,R,L,resolution(R),wide=True,return_pose=True,only_pose=True)
        h=a[0];h=h[h[:,3]>0]
        # Include central, outer and nearly open patches.
        pts=h[rng.choice(len(h),64),:3]+rng.uniform(-1.2,1.2,(64,3))*WINDOW
        low=np.array([0.,.04,-.4]);high=np.array([2.16,1.48,1.6])
        sites=pts[np.all((pts>=low)&(pts<=high),axis=1)]
        y=np.column_stack([np.tile([L,R],(len(sites),1)),sites[:,::-1]])
        # A separate lattice of query points is used, with a full search by KD tree.
        exact=direct(h,sites)
        by_length=sample(name,y,True);plain=sample(name,y,False)
        coarse=at(name,y)
        data.extend(dict(i=i,L=L,R=R,x=j[0],b=j[1],h=j[2],ref=q,aligned=d,fine=u,coarse=v)
           for j,q,d,u,v in zip(sites,exact,by_length,plain,coarse))
    d=pd.DataFrame(data)
    d.to_csv(FIELDS/(name+'_holdout.csv'),index=False)
    summary=[]
    for k in ['coarse','fine','aligned']:
        e=(d[k]-d.ref).abs()
        r=dict(name=name,method=k,seed=seed,n=len(d),mae=e.mean(),q95=e.quantile(.95),q99=e.quantile(.99),maximum=e.max(),
             threshold_flips=((d[k]>.2)!=(d.ref>.2)).sum(),bias=(d[k]-d.ref).mean())
        summary.append(r)
    print(summary[-1],flush=True)
    return summary
def main():
    for n in TYPE:
        q=pd.read_csv(FIELDS/(n+'_offgrid.csv'))
        q['initial_warp']=q.aligned
        q['aligned']=sample(n,q[['L','R','h','b','x']].values,True)
        q.to_csv(FIELDS/(n+'_repaired.csv'),index=False)
    rows=[]
    with Meter(.5) as log:
        for n in TYPE:
            log.active=n
            rows+=random_check(n)
            dump(FIELDS/'holdout.csv',rows)
    if log.records:dump(FIELDS/'holdout_device.csv',log.records)
if __name__=='__main__':main()