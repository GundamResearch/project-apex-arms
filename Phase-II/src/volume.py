"""BF. Bilateral purchase on an obstacle with finite volume."""
from reach import *
from device_log import cp,Meter,sync,model
from time import perf_counter
from scipy.stats import qmc
import pandas as pd,sys
BF=OUT/'object'
CONFIG={'trunk':('basis',2.60,1.25,.04),'compact':('basis',1.65,1.15,.04),
       'broad':('basis',.70,.70,.04),'limited':('narrow',2.60,1.25,.04),
       'offset':('shift',2.60,1.25,.04),'hook':('inner',2.60,1.25,.04)}
# Do not conflate a three-dimensional shape with an observed prey species.
L,R,H,B,X=GRIDS=[np.linspace(.5,2.5,41),np.linspace(.4,2.,17),np.linspace(-.75,2.75,57),np.linspace(.12,2.,48),np.linspace(-.25,4.75,81)]
DIMS=tuple(len(x) for x in GRIDS)
def path(c):return BF/(c+'.npz')
def ell(c):
    name,a,g,h=CONFIG[c]
    return np.array([a,1.,g])
def allowance(b):return np.minimum(.085,.045+.025*b)
def tiered(name,quality=1):
    # 2 * (0..1) threshold for the three relative absolute rotations.
    u=80*quality;v=40*quality
    a=angles(2.,(u+1,u+1,v+1),name)
    m=np.meshgrid(np.arange(u+1),np.arange(u+1),abs(4*np.arange(v+1)-2*v),indexing='ij')
    top=np.maximum.reduce(m).ravel()
    k=np.maximum(0,(top+4*quality-1)//(4*quality)-4)
    assert k.min()==0 and k.max()==16
    return a,k
def pack(name,length,theta,tier):
    vals,bones=pose(theta,length,name,True)
    O=geom(name)[0]
    valid=bones['clear'];c=np.nonzero(valid)[0]
    # Consecutive neighbouring poses improve spatial coherence.
    ids=c
    def to(x,w):
        a=np.atleast_2d(x).copy();a[:,0]-=O[0];a[:,1]*=-1;a[:,2]=O[2]-a[:,2]
        return np.column_stack([a,np.broadcast_to(w,len(a))])
    return dict(body=to(O,0),elbow=to(bones['J'][ids],0),wrist=to(bones['K'][ids],0),
         finger=to(bones['D'][ids],vals[ids,3]),tier=tier[ids].astype('i4'),idx=ids)
def limit(case,x,h):
    name,a,c,pad=CONFIG[case]
    f=hull(name);O=geom(name)[0]
    support=np.sqrt(np.sum((f[:,:3]*ell(case))**2,axis=1))
    u=f[:,0]*O[0]+f[:,2]*O[2]+f[:,3]-pad
    return np.max((x[:,None]*f[:,0]-h[:,None]*f[:,2]+u)/support,1)
@lru_cache(maxsize=10)
def centres(case):
    h,b,x=np.meshgrid(H,B,X,indexing='ij')
    xx,hh=np.meshgrid(X,H)
    cutoff=limit(case,xx.ravel(),hh.ravel()).reshape(hh.shape)
    valid=b<=cutoff[:,None,:]
    return np.stack([x,b,h],-1),valid,cutoff
def filter_sites(c,table,xyz):
    # Necessary AABB condition. Shell tolerance is measured in physical distance.
    x,b,h=xyz.T
    if not len(table['finger']):return np.zeros(len(b),bool)
    lo=table['finger'][:,:3].min(0);hi=table['finger'][:,:3].max(0)
    rad=b[:,None]*ell(c)[None,:]+allowance(b)[:,None]+1.e-5
    d=xyz.copy();d[:,1]=0.
    return ((d-rad<=hi)&(d+rad>=lo)).all(1)
def evaluate(table,case,L0,centers,return_index=False):
    """FP64 exhaustive direct score on already thorax-cleared target centres."""
    O,J,K,D=(table[k][:,:3] for k in ('body','elbow','wrist','finger'))
    F=table['finger'][:,3];tier=table['tier'];answers=[];sources=[]
    segment=ell(case);u=np.sqrt(L0)/segment.min()
    for x,b,h in centers:
        m=np.array([x,0.,h])
        t=(D-m)/segment
        rr=np.linalg.norm(t,axis=1)
        delta=abs(rr-b)
        tol=allowance(b)
        i=np.flatnonzero(delta<=tol/segment.min())
        n=t[i]/segment
        length=np.linalg.norm(n,axis=1)
        error=np.linalg.norm((D[i]-m)*(1.-b/rr[i,None]),axis=1)/tol
        z=F[i]*np.maximum(1.-error**2,0.)**2
        z*=abs(n[:,1])>=.4*length
        fine=(np.sum(n*(D[i]-K[i]),axis=1)<=.2*length*np.linalg.norm(D[i]-K[i],axis=1))
        for a,d,rad in [(np.broadcast_to(O,J[i].shape),J[i],.062),(J[i],K[i],.047),(K[i],K[i]+.55*(D[i]-K[i]),.044)]:
            p=(a-m)/segment;v=(d-a)/segment
            u0=np.clip(-np.sum(p*v,axis=1)/np.sum(v*v,axis=1),0,1)
            fine&=np.linalg.norm(p+v*u0[:,None],axis=1)>=b+u*rad
        good=np.where(fine,z,0.)
        arr=np.zeros((2,17))
        for j,v in enumerate([good,z]):np.maximum.at(arr[j],tier[i],v)
        ans=np.maximum.accumulate(arr,axis=1)
        if return_index:
            goal=[]
            for r in range(17):
                w=np.where(tier[i]<=r,good,0.)
                goal.append(int(table['idx'][i[np.argmax(w)]]) if len(w) and w.max()>0 else -1)
            sources.append(goal)
        answers.append(ans)
    if return_index:return np.stack(answers),np.array(sources)
    return np.stack(answers)
@lru_cache
def kernel(wide):
    src=(ROOT/'src'/'object.cu').read_text(encoding='utf-8')
    k=cp.RawKernel(src,'grasp',options=('-std=c++17','--fmad=false')+(('-DDOUBLE=1',) if wide else ()))
    k.compile()
    return k
def accelerated(table,case,L0,xyz,wide=False,chunk=8192):
    g=kernel(wide)
    typ=np.float64 if wide else np.float32
    a,_,z=ell(case)
    p=[cp.asarray(np.ascontiguousarray(table[k],dtype=typ)) for k in ['body','elbow','wrist','finger']]
    tier=cp.asarray(table['tier'])
    q=cp.asarray(np.ascontiguousarray(np.column_stack([xyz,allowance(xyz[:,1])]),dtype=typ))
    r=cp.empty((len(xyz),2,len(R)),dtype='f4')
    s=[typ(1./a),typ(1./z),typ(np.sqrt(L0)),typ(1./min(a,1.,z))]
    for i in range(0,len(xyz),chunk):
        c=min(chunk,len(xyz)-i)
        g((c,),(128,),(*p,tier,np.int32(len(tier)),q[i:],*s,r[i:]))
    return r.get()
def pilot():
    BF.mkdir(exist_ok=True,parents=True)
    rows=[]
    for case in ['trunk','compact','broad','limited','offset','hook']:
        name=CONFIG[case][0]
        theta,t=tiered(name)
        a,mask,cut=centres(case)
        for u in (1.,1.55):
            bef=perf_counter();T=pack(name,u,theta,t);prep=perf_counter()-bef
            b=a[mask];b=b[filter_sites(case,T,b)]
            y=qmc.Sobol(1,seed=7814).random_base2(10).ravel()
            xyz=b[(y*len(b)).astype(int)]
            chk=accelerated(T,case,u,xyz)
            p=np.r_[np.arange(12),np.flatnonzero(chk[:,0,-1]>.05)[:14],np.flatnonzero(chk[:,1,-1]>.05)[:10]]
            assert len(p)>0
            for wide in [True,False]:
                before=perf_counter();q=accelerated(T,case,u,xyz,wide)
                sec=perf_counter()-before
                if wide:ref=evaluate(T,case,u,xyz[p])
                err=abs(q[p]-ref)
                rows.append(dict(case=case,L=u,fp64=wide,n=len(ref),max_abs=err.max(),MAE=err.mean(),valid_joints=len(T['tier']),angles=len(t),n_grid=mask.size,n_hull=mask.sum(),n_box=len(b),prep_s=prep,gpu1024=sec,
                    open_R1=np.mean(q[:,1,6]>0),clear_R1=np.mean(q[:,0,6]>0),open_R2=np.mean(q[:,1,-1]>0),clear_R2=np.mean(q[:,0,-1]>0)))
            print(case,u,len(T['tier']),len(b),round(prep,3),round(sec,3),'err',err.max(),'share',np.round(np.array([rows[-1][k] for k in ('open_R1','clear_R1','open_R2','clear_R2')]),3),flush=True)
    pd.DataFrame(rows).to_csv(BF/'pilot.csv',index=False)
if __name__=='__main__':pilot()