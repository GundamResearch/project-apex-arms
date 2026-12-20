"""S17. Alternative equal-area masks under a shear check.
Smooth from two signed distance fields. No route is re-anchored.
"""
from universal_shape import *
import corridor_open as old,path_audit as pa
from scipy.ndimage import gaussian_filter as blur
from scipy.spatial import cKDTree
from section_fem import warping
from functools import lru_cache
from monitor import Meter
from concurrent.futures import ThreadPoolExecutor
D=RES/'smooth17'
def witnesses(part):
    p,d=old.points(part)
    s,px=base_mask('S',part);ctr=np.argwhere(s)[:,::-1].mean(0)+.5
    # Use old nearest boundary points as witnesses for intersecting paths.
    u,v=pa.edges(binary_fill_holes(s),px,ctr)
    near=p[d<=0]
    outside=[p[d>0]]
    for j in range(0,len(near),512):
        z=near[j:j+512];delta=z[:,None]-u
        dist2=np.sum(np.maximum(abs(delta)-v,0.)**2,axis=2)
        i=dist2.argmin(1)
        closest=u[i]+np.clip(z-u[i],-v[i],v[i])
        assert abs(np.linalg.norm(closest-z,axis=1)+d[d<=0][j:j+512]).max()<1.e-8
        outside.append(closest)
    return np.vstack(outside)*1000
@lru_cache(None)
def base(part,r=1):
    s,p=base_mask('S',part)
    ref=s
    n=int(s.sum()*r*r);dx=5./r;step=dx/1000
    g=gauges(profile(s,p))
    v=warping(s,p,1)[0]
    y,x=np.where(s)
    s=np.pad(s[y.min():y.max()+1,x.min():x.max()+1],10).repeat(r,axis=0).repeat(r,axis=1)
    ctr=np.argwhere(s)[:,::-1].mean(0)
    axes=np.indices(s.shape).transpose(1,2,0)[:,:,::-1]
    coords=(axes-ctr)*dx
    wk=witnesses(part)
    gap=cKDTree(wk).query(coords.reshape(-1,2))[0].reshape(s.shape)-dx/np.sqrt(2)
    full=binary_fill_holes(s)
    c,nc=label(full)
    dto=dist(~full)*dx
    surf=(dist(full)-dist(~full))*dx
    surf-=np.sign(surf)*dx*.5
    costs=[(dist(c==j)-dist(c!=j))*dx for j in range(1,nc+1)]
    sizes=[(c==j).sum()for j in range(1,nc+1)]
    main=1+int(np.argmax(sizes));comp=costs[main-1]
    branch=None if nc==1 else costs[2-main]
    return s,v,n,g,dx,step,coords,gap,surf,comp,branch,nc
def metric(z,pre):
    return z['J']/pre['J'],z['q95_unit_tau']/pre['q95_unit_tau']
def opt(p):
    part,r,extra,margin,width,growth,loading,rule=p
    s,v,n,g,dx,step,coords,gap,surf,comp,br,nc=base(part,r)
    # Signed obstacle field, topologically separated tibia and fibula.
    size=width/dx
    outline=blur(comp,size)+extra
    if br is not None:
        branch=blur(br,size)+growth
        dist0=blur((comp-br)*.5,size)
        outline=np.maximum(np.minimum(outline,dist0-dx*.93),np.minimum(branch,-dist0-dx*.93))
    # Digital collision clearance takes precedence over smoothing.
    near=gap-margin
    f=-np.logaddexp(-outline/width,-near/width)*width
    # Smooth interpolation of the protected exterior.
    avail=f>0
    if avail.sum()<n*1.15 or label(avail)[1]!=nc:return None
    # Optimise the cavity score subject to exact occupied area.
    baseDepth=blur(dist(avail)*dx,max(.72,size*.3))
    depth=f if rule==0 else baseDepth if rule==1 else .6*baseDepth+.4*f
    if br is not None:
        depth=depth+np.where(dist0<0,loading,0.)
    pos=coords[avail];cost=depth[avail]
    delta=np.zeros(2);scale=np.mean(np.sum(pos**2,axis=1))
    choices=[]
    for i in range(11):
        # An approximately planar thickness gradient balances the material centroid.
        val=cost+pos@delta
        ii=np.argpartition(val,n-1)[:n]
        bias=pos[ii].mean(0)
        err=np.linalg.norm(bias)
        choices.append((err,i,ii))
        if err<dx*.15:break
        delta+=bias*33./scale
    limit,_,ii=min(choices,key=lambda z:z[0])
    if limit>margin-1.e-4:return None
    a=avail.copy();select=np.zeros(len(cost),bool);select[ii]=True;a[avail]=select
    void=avail&~a
    if label(a)[1]!=nc or label(void)[1]!=nc or not np.array_equal(binary_fill_holes(a),avail):return None
    wall=(dist(avail)[void].min()-np.sqrt(2))*dx
    if wall<15:return None
    z=stress(a,np.array([step,step]),g)
    if z[0]>1.20 or max(z[1:])>=1.:return None
    w=warping(a,step,1)[0]
    j,q=metric(w,v)
    res=dict(part=part,variant='smooth',r=r,extra=extra,buffer=margin,width=width,growth=growth,loading=loading,
      method=rule,shift_mm=limit,min_guard_mm=float(np.min(gap[avail]))-limit,mm_wall=wall,
      pitch=step,expand=z[0],centres=z[1],solid=z[2],worst=max(z[1:]),J=j,q95=q,
      elements=w['elements'],weak=w['weak_residual'])
    return res,a
def run(r=1,workers=4):
    dest=D/f'r{r}';dest.mkdir(exist_ok=True,parents=True)
    tic=time.perf_counter();finished=[]
    for part in PARTS[:2]:
        base(part,r)
        sampling=list(itertools.product([part],[r],[8,12,16,20,24],[3.,6.,10.],[4.,8.,12.],[0,6,12]if part=='Shank'else[0],[-6.,2.,10.]if part=='Shank'else[0],[0,1,2]))
        start=len(finished)
        with Meter('smooth17_'+part+str(r),2.)as meter,ThreadPoolExecutor(workers)as pool:
            meter.stage='discovery'
            for num,sol in enumerate(pool.map(opt,sampling)):
                if sol is None:continue
                d,a=sol;d['n']=num;d['index']=len(finished);finished.append(d)
        selected=finished[start:]
        if finished:table(dest/'designs.csv',finished)
        print(part,len(sampling),len(selected),'time',round(time.perf_counter()-tic,2),flush=True)
        if not selected:continue
        for val in [1.,1.02,1.05,1.1,2.]:
            choices=[d for d in selected if d['q95']<=val and d['J']>=1.]
            if choices:
                z=min(choices,key=lambda d:d['worst'])
                print('q95 cap',val,'id',z['index'],'worst',round(z['worst'],4),'J',round(z['J'],4),'q95',round(z['q95'],4),'guard',round(z['min_guard_mm'],2),flush=True)
        print('least shear',min(d['q95']for d in selected),flush=True)
    if finished:checkpoint('S17_design',res=r,n=len(finished),sha=sha(dest/'designs.csv'))
if __name__=='__main__':run(*map(int,sys.argv[1:]))