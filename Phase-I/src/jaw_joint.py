"""Equal-budget experiment. Optimize the weakest within-draw force ratio over 18 tasks.
Every condition is checked separately in the untouched CPU holdout implementation."""
from jaw_audit import *
import jaw_audit as ja
from monitor import Meter
import itertools,argparse,moocore,functools
OUT=RES/'jaw_joint'
PROT=ROOT/'docs/稳健咬合复验.md'
TASKS=list(itertools.product(CASES,('mixed','affine','iso'),(0.,1.)))
def ensemble(seeds,bits):
    a=np.vstack([qmc.Sobol(13,scramble=True,seed=k).random_base2(bits) for k in seeds])
    low,high=np.array(list(BANDS.values())).T
    params=low+(high-low)*a
    d=raw_cpu(X0,params)
    ok=np.all(d>0,axis=1)
    return params,ok,d
def raw_cpu(a,p):
    g=geometry(a)
    pars=dict(zip(BANDS,p.T))
    stack=[]
    for task,m,v in TASKS:
        d=ja.solve(g,task,pars,m,v)
        stack.append(np.where(d['raw_open'],d['out'],0.))
    return np.stack(stack,axis=1)
def paired_cpu(a,p,b):
    y=raw_cpu(a,p)
    ratio=y/b
    return np.stack([ratio.min(1),ratio[:,0]])
def format_geometry(x,q):
    gg=q['shape']; h=x[1]
    return np.ascontiguousarray(np.stack([h,gg['dz'][0],x[3],2.5*x[4]+1.30*x[3],gg['muscle_ratio'][0],
        g*sum(gg['group_kg'][i]*(gg['groups'][i][0]-2.5*x[4]) for i in range(2)),
        q['neck_torque'],1.32*ja.T0*gg['bone_ratio'][0]*(1-.09*x[26])/.91*gg['dz'][0]/h,
        1.32*ja.T0/.95*q['crown']**2,q['out5'],x[23],x[25]],axis=1),dtype='f8')
def launch(x,p,b,sanity=False):
    import cupy as cp
    fn=cp.RawKernel((ROOT/'src/jaw_joint.cu').read_text('ascii'),'task_floor',options=('--std=c++17',))
    f0=np.ascontiguousarray(np.stack([T,L,r,r/R0],axis=1))
    ns=len(p);nd=len(x)
    a,k,u,ref=[cp.asarray(np.ascontiguousarray(v)) for v in (x,p,f0,b)]
    y=cp.empty((2,nd,ns),dtype='f8')
    start=cp.cuda.Event();end=cp.cuda.Event()
    fn.compile()
    start.record()
    fn(((nd*ns+255)//256,),(256,),(a,k,u,ref,y,np.int32(ns),np.int32(nd)))
    end.record();end.synchronize()
    return y.get(),float(cp.cuda.get_elapsed_time(start,end))
def summary(x):
    lo,m5=x
    r,p50,p90=np.percentile(lo,[10,50,90],axis=1)
    return np.stack([r,p50,p90,(lo>1.05).mean(1),(lo<.95).mean(1),(lo<=0).mean(1),
        (m5>1.05).mean(1),np.median(m5,axis=1),np.mean(lo,axis=1)],axis=1)
HEAD=['p10','median','p90','gain','loss','invalid','m5gain','m5med','mean','reach','speed','neck','bite','yaw']
def genotype():
    z=np.load(RES/'balance/pool.npz')
    ids=z['index'][z['feasible']]
    x=z['A'][:,ids].copy()
    assert len(ids)==10773
    n=len(ids)*32
    z=qmc.Sobol(4,scramble=True,seed=370267).random_base2(19)[:n].T
    p=LOW[23:27,None]+z*(HIGH[23:27,None]-LOW[23:27,None])
    p[2]=np.floor(z[2]*8)+9
    return ids,x,p
def stream(arm,ids,x,p,limit=None):
    count=x.shape[1] if arm=='H' else p.shape[1]
    if limit:count=min(count,limit)
    for i in range(0,count,8192):
        ii=np.arange(i,min(i+8192,count))
        if arm=='H':a=x[:,ii].copy()
        else:
            a=x[:,ii//32].copy() if arm=='X' else np.tile(X0[:,None],(1,len(ii)))
            a[23:27]=p[:,ii]
        yield ii,a
def proposal(arm,i,ctx):
    ids,x,p=ctx
    if arm=='H':return x[:,i].copy()
    a=x[:,i//32].copy() if arm=='X' else X0.copy()
    a[23:27]=p[:,i]
    return a
def query(x):
    q=evaluate(x,detail=True)
    # Three tooth locations and the original planning threshold for a 35-cm clearance.
    wide=2*np.arcsin(.35/(2*q['out5']))*.29*q['arm']/(.3741111*q['lf'])
    loc=np.stack([q['out5'],.95*np.ones_like(wide),4.75-2.5*x[4]-1.3*x[3]])
    fit=(loc.min(0)>=.67*x[1]*x[24])&(loc.max(0)<=1.30*x[1])
    keep=(q['feasible']>=1.)&(wide<=.36)&fit
    o=evaluate(X0)
    other=np.stack([q['reach']/o['reach'],o['close_s']/q['close_s'],q['neck'],q['bite']/o['bite'],o['yaw']/q['yaw']],axis=1)
    return format_geometry(x,q),keep,other
def pick(arm,N,good,metrics,ctx):
    ii=np.flatnonzero(good); w=metrics[ii]
    p10,md,p90,gain,loss,invalid,gm,mm,mean,reach,speed=w[:,:11].T
    # Quantile, median, success and loss are conditionwise worst figures, all maximize after sign.
    scores=np.stack([p10,md,gain,-loss,reach,speed],axis=1)
    pareto=np.zeros(N,bool)
    # Keep both copies of any ties in objective space.
    pareto[ii]=moocore.is_nondominated(scores,maximise=True,keep_weakly=False)
    ok=(reach>=.98)&(speed>=.90)
    def order(*v):return np.lexsort([ii]+[-e for e in reversed(v)])
    picked=[]
    for title,ind,mask in [
        ('joint',order(gain,p10,md,reach,speed),ok),
        ('lower',order(p10,md,gain,reach,speed),ok),
        ('balance',order(np.minimum.reduce([np.minimum(reach,speed),p10,md]),gain,md,p10),ok),
        ('free',order(gain,p10,md,reach,speed),np.ones(len(w),bool))]:
        j=next(j for j in ind if mask[j] and ii[j] not in [a['proposal'] for a in picked] and pareto[ii[j]])
        i=int(ii[j]);a=proposal(arm,i,ctx)
        picked.append(dict(key=arm+str(len(picked)+1),arm=arm,rule=title,proposal=i,axial=int(ctx[0][i if arm=='H' else i//32]) if arm!='D' else -1,
                      **dict(zip(HEAD,metrics[i])),**dict(zip(NAMES[23:27],a[23:27]))))
    r=dict(arm=arm,total=N,valid=len(ii),passing_floor=int(ok.sum()),pareto=int(pareto.sum()),
           passing_front=int((pareto[ii]&ok).sum()),max_joint=float(gain[ok].max()),max_lower=float(p10[ok].max()),
           n_gain_half=int(np.sum((gain>.5)&ok)),n_p10_gt1=int(np.sum((p10>1.0)&ok)),max_unrestricted=float(gain.max()))
    return r,picked,pareto
def train(smoke=False):
    t=time.perf_counter();OUT.mkdir(exist_ok=True)
    P,valid,B=ensemble([370268],9);P=P[valid];B=B[valid]
    ctx=genotype();ids,x,p=ctx
    keep=[];panels=[];times=[];checks=[];files={}
    seconds=0.
    with Meter('jaw_joint'+('_dry' if smoke else ''),.075) as mon:
        mon.stage='compile'
        v=np.stack([X0]+[x[:,np.flatnonzero(ids==j)[0]] for j in [8317,12113,18670]],axis=1)
        raw,tgpu=launch(query(v)[0],P,B)
        for j in range(v.shape[1]):
            a=paired_cpu(v[:,j],P,B)
            delta=abs(a-raw[:,j]).max()
            assert delta<1.e-10,(delta,j)
            checks.append(dict(arm='anchor',i=j,abs_error=delta))
        for arm in ['H','D','X']:
            N=10773 if arm=='H' else p.shape[1]
            good=np.zeros(N,bool); metrics=np.full((N,len(HEAD)),np.nan)
            mon.stage=arm
            for ii,a in stream(arm,*ctx,limit=4096 if smoke else None):
                c,valid_c,other=query(a)
                good[ii]=valid_c
                ix=np.flatnonzero(valid_c)
                if not len(ix):continue
                y,gt=launch(c[valid_c],P,B)
                assert (y>=0.).all() and np.isfinite(y).all()
                times.append(dict(arm=arm,first=ii[0],last=ii[-1],valid=len(ix),gpu_ms=gt))
                metrics[ii,:]=np.c_[metrics[ii,:9],other]
                metrics[ii[ix],:9]=summary(y)
                for u in set([len(ix)//3,len(ix)-1]):
                    e=abs(y[:,u]-paired_cpu(a[:,ix[u]],P,B)).max()
                    assert e<1.e-10,(e,arm,ii[0])
                    checks.append(dict(arm=arm,i=ii[ix[u]],abs_error=e))
                if ii[0]%65536==0:print(arm,ii[-1]+1,'valid',int(good.sum()),flush=True)
            if smoke:continue
            mon.stage=arm+'_front'
            report,picked,pareto=pick(arm,N,good,metrics,ctx)
            keep+=picked;panels.append(report);print(report,flush=True)
            files[arm+'_metrics']=metrics;files[arm+'_valid']=good;files[arm+'_front']=pareto
            np.savez_compressed(OUT/(arm+'.npz'),metrics=metrics,valid=good,front=pareto,columns=HEAD)
            checkpoint('jaw_joint_arm',**report)
    if smoke:
        print('dry',len(checks),'absolute',max(d['abs_error'] for d in checks));return
    table(OUT/'selection.csv',keep);table(OUT/'arms.csv',panels);table(OUT/'checks.csv',checks);table(OUT/'timing.csv',times)
    np.savez_compressed(OUT/'design.npz',axial_ids=ids,teeth=p,draws=P,ref=B,order=np.array([f'{a}_{m}_{s}' for a,m,s in TASKS]))
    j=files['D_valid']&files['X_valid'];D=files['D_metrics'];X=files['X_metrics']
    j&=(np.minimum(D[:,9],X[:,9])>=.98)&(np.minimum(D[:,10],X[:,10])>=.90)
    dx=X[j,3]-D[j,3]
    n=sum(q['valid'] for q in panels)
    raw=dict(seconds=time.perf_counter()-t,training=len(P),scenarios=n*len(P),evaluations=n*len(P)*18,
          total=sum(q['total'] for q in panels),eligible=n,seed=370268,pairs=int(j.sum()),higher=int((dx>0).sum()),
          lower=int((dx<0).sum()),tie=int((dx==0).sum()),mean_delta=float(dx.mean()),
          checks=len(checks),max_abs=max(d['abs_error'] for d in checks),
          kernel_ms=sum(r['gpu_ms'] for r in times),selection=sha(OUT/'selection.csv'),protocol=sha(PROT))
    writej(OUT/'train.json',raw);checkpoint('jaw_joint_train',**raw);print(raw)
if __name__=='__main__':
    train('--smoke' in sys.argv)
