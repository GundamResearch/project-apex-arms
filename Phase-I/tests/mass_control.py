"""Independent selection + high-accuracy integration for all matched leaders.
Timing and rotation are recomputed with scalar adaptive quadrature and a bracketed root.
The transfer equations are kept fixed and the paired columns are assembled from keys.
"""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from mass_match import *
from scipy.integrate import quad
from scipy.optimize import brentq
def score(c,j):
    v={k:(float(r[j]) if np.ndim(r) else float(r)) for k,r in c.items()}
    def eff(speed):
        sig=v['sigma']*(v['qmin']+(1-v['qmin'])*(speed/v['vstar'])**2)
        res=math.sqrt(max(0.,1.-(sig/v['limit'])**2))
        a=min(v['startcap'],res*v['drive']/(1.+speed/v['velcut']),v['power']/max(.01,speed)-v['cost']*(.40+.0375*speed**2))
        b=min(v['brakecap'],v['brake']*res)
        return a-v['gravity'],b-v['gravity']
    if min(eff(4.))<=0 or not (v['margin']>=1 and v['strain']<=.36 and v['bite']>0 and v['lat']>0):
        return None
    st=quad(lambda u:1./eff(u)[0],0.,4.,points=[.01],epsrel=1.e-9,limit=180)[0]
    br=quad(lambda u:u/eff(u)[1],0.,4.,epsrel=1.e-9,limit=180)[0]
    rate=lambda w:(1.+w/v['yr'])/v['alpha']
    w=brentq(lambda w:quad(lambda r:r*rate(r),0.,w)[0]-math.pi/4,0.,30.)
    turn=2*quad(rate,0.,w)[0]
    return np.array([v['bite'],st,br,turn,v['lat'],v['margin'],v['cost'],v['reach'],v['foot']])
def compare(x,b):
    r=x/b
    r[[1,2,3,6,8]]=1/r[[1,2,3,6,8]]
    return r
def gate(r):return (r>=1.).all(axis=0)&(r>=1.05).any(axis=0)
def main():
    t=time.perf_counter()
    z=np.load(OUT/'vectors.npz')
    names,ix,x,iso,norm=content()
    assert np.array_equal(names,z['names'])
    d=np.load(RES/'dynamic.npz');n=len(names)
    r1=compare(d['Y'][:,ix],z['same_size_reference'])
    r2=compare(z['normalized_y'],d['Y'][:,[0]])
    qn=evaluate(norm,detail=True)
    un=z['normalized_y']
    normok=(qn['feasible']>=1)&(un[1]<1e6)&(un[2]<1e6)&(un[4]>0.)&(un[5]>=1.)&(qn['strain']<=.36)&(un[0]>0)
    ok1=gate(r1)&d['feasible'][ix]&z['same_size_refok']
    ok2=gate(r2)&normok
    assert np.array_equal(ok1,z['same_size_early']) and np.array_equal(ok2,z['normalized_early'])
    good=np.flatnonzero(ok1|ok2)
    # Include all near misses by 0.005 percentage points to check classification sensitivity.
    close=np.flatnonzero(((r1.min(0)>.99995)&(r1.max(0)>1.04995))|((r2.min(0)>.99995)&(r2.max(0)>1.04995)))
    assert set(good)<=set(close)
    keep=np.unique(np.r_[good,close])
    A=np.column_stack([X0,iso[:,keep],x[:,keep],norm[:,keep]])
    m=len(keep)
    q=evaluate(A,detail=True)
    work=np.stack([tr.work_independent(A[:,j]) for j in range(A.shape[1])],1)
    wref=np.vstack([z['work'][0],z['work'][1+keep],np.load(RES/'transfer.npz')['cost'][ix[keep]],z['work'][1+n+keep]])
    err=abs(work.T-wref).max()
    assert err<1e-10
    entries=[];trials=[];wr=0.;total=0;leaders={};records=[]
    for frame in ['published_train','published_late','local_train','local_late']:
        load=np.load(RES/'holdout/loads.npz')[frame]
        src=np.vstack([load[0],load[0]*x[0,keep,None],load[ix[keep]],z[frame+'_norm_peak'][keep]])
        if frame=='published_train':
            err_peak=0.
            for j in [0,m,2*m,3*m]:
                peak=tr.brute_peak(A[:,j])
                err_peak=max(err_peak,abs(src[j]-peak).max())
            assert err_peak<1e-8
        for scene,props in dy.SCENARIOS.items():
            c=dy.constants(A,q,src.max(1),work,scene=props)
            y=[score(c,j) for j in range(A.shape[1])]
            total+=len(y)
            for kk,i in enumerate(keep):
                for arm,l,r,flag,target in [('same_size',1+m+kk,1+kk,ok1,r1),('normalized',1+2*m+kk,0,ok2,r2)]:
                    refvalid=y[r] is not None
                    valid=y[l] is not None and q['feasible'][l]>=1 if arm=='normalized' else y[l] is not None
                    paired=refvalid and valid
                    ratio=compare(y[l],y[r]) if paired else None
                    strict=bool(paired and gate(ratio))
                    ref=(names[i],arm)
                    if frame=='published_train' and scene=='level':
                        assert strict==flag[i],(ref,strict,flag[i])
                        if paired:wr=max(wr,max(abs(ratio/target[:,i]-1)))
                    if flag[i]:
                        leaders.setdefault(ref,[]).append(valid and ((not refvalid) or strict))
                        records.append(dict(id=names[i],arm=arm,frame=frame,environment=scene,reference_ok=refvalid,proposal_ok=valid,
                           paired=paired,strict=strict if paired else '',metric=dy.METRICS[ratio.argmin()] if paired else '',minvalue=min(ratio) if paired else ''))
    assert all(len(v)==24 for v in leaders.values())
    assert not any(all(v) for v in leaders.values())
    table(OUT/'adaptive.csv',records)
    v=dict(n=n,n_leaders=len(good),close=len(close),trials=total,comparisons=len(records),matched=int(ok1.sum()),normalized=int(ok2.sum()),
      all_pass=0,max_relative_nominal=wr,peak_error_MPa=err_peak,max_abs_work_error=err,seconds=time.perf_counter()-t)
    print(v);writej(OUT/'audit.json',v)
if __name__=='__main__':main()
