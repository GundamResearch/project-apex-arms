"""BG. Moving demes with conditional climate and productivity histories."""
from io_apex import *
from climate import E,KEYS,AGES,miami,sat,TICKS
from anatomy import V0,BASE,TAG,GROUPS
from seasonal import metrics
from functools import lru_cache
from scipy.special import expit,logit
from scipy.ndimage import gaussian_filter1d
from itertools import product
import numpy as np,pandas as pd
HAB=OUT/'habitat'
CELLS=8
NINT=264
SCENARIOS=('historic','wooded','open','damped','dry','wet','omit','focus','mixed','early','reverse','constant','analogue')
COLUMNS=[f'T{i:02d}' for i in range(1,13)]+[f'P{i:02d}' for i in range(1,13)]+['npp','woody','rough','land','temp','meanP','rel_sea','co2']
def surfaces(order):
    # Uniform ellipsoid with the same variance ratios, rescaled to mass/1000 m³.
    # Surface area integral under an axial affine map of a unit sphere.
    a=np.sqrt(5.*np.linalg.eigvalsh(V0))
    a*=((BASE/1.e3)/((4./3)*np.pi*np.prod(a,axis=1)))[:,None]**(1./3)
    z,w=np.polynomial.legendre.leggauss(order)
    p=np.pi*(1+z)
    x=np.outer(np.sqrt(1-z*z),np.cos(p));y=np.outer(np.sqrt(1-z*z),np.sin(p))
    unit=np.stack([x,y,np.broadcast_to(z[:,None],x.shape)],2)
    weights=np.pi*np.outer(w,w)
    out=[]
    for q in a:
        out.append(np.sum(np.linalg.norm(unit/q,axis=2)*weights)*np.prod(q))
    return np.array(out),a
def area_table():
    y,a=surfaces(128);z,_=surfaces(256)
    j=pd.DataFrame(dict(region=TAG,a=a[:,0],b=a[:,1],c=a[:,2],area_m2=z,difference=abs(z-y)))
    return j
@lru_cache(maxsize=1)
def armarea():
    x=area_table().area_m2.values
    return np.array([x[g].sum() for g in GROUPS])
def matrix(q,key):
    data=q.pivot(index='age',columns='region',values=key).reindex(index=TICKS,columns=KEYS)
    assert data.notna().all().all(),key
    return data.to_numpy()
@lru_cache(maxsize=6)
def seasonal(file='seasonal'):
    d=pd.read_csv(E/(file+'.csv'))
    def months(k):return np.stack([matrix(d,k+str(j+1)) for j in range(12)],-1)
    return months('t'),months('p'),d
@lru_cache(maxsize=1)
def mixed():
    p=pd.read_csv(E/'foam_samples.csv');d=pd.read_csv(E/'environment.csv')
    def by(k):
        return np.stack([np.interp(TICKS,q.age.values,q[k].values) for name in KEYS for q in [p[p.region==name].sort_values('age')]],1)
    def full(k):return np.stack([by(k+str(i+1)) for i in range(12)],-1)
    t=matrix(d,'mat_C')[...,None]+.8*full('soil_anom_month_')
    p12=full('mm_day_')*(365/12)
    assert np.max(abs(t.mean(2)-matrix(d,'mat_C')))<1.e-5
    return t,p12
def analog(T,P):
    # External analogue fitted to plant localities from the actual branch, as a labelled sensitivity.
    from vegetation import clean,features,predict
    q=clean(pd.read_csv(E/'sites.csv'))
    v=q[q.src=='veg'].copy()
    y=pd.DataFrame(metrics(T.reshape(-1,12),P.reshape(-1,12)))
    y['growing']=np.maximum(0.,T.reshape(-1,12)-5.).mean(1)
    y['flag']='ok';y['age']=np.tile(TICKS[:,None],(1,CELLS)).ravel()
    y=clean(y)
    a=pd.concat([v,y],ignore_index=True)
    X=features(a)['climate'];tr=np.arange(len(a))<len(v)
    return predict(X,a.open.values,tr,~tr).reshape(T.shape[:2])
@lru_cache(maxsize=60)
def scene(name='historic',shore='native'):
    if name not in SCENARIOS:raise KeyError(name)
    a,b,d=seasonal({'omit':'without_57_6','focus':'small_window'}.get(name,'seasonal'))
    if name=='mixed':a,b=mixed()
    t=a.copy();p=b.copy()
    if name=='dry':
        t+=(matrix(d,'zone_16')-matrix(d,'zone_50'))[...,None];p*=.72
    if name=='wet':
        t+=(matrix(d,'zone_84')-matrix(d,'zone_50'))[...,None];p*=1.35
    if name=='damped':
        t=.5*t+.5*t.mean(0);p=.5*p+.5*p.mean(0)
    if name=='early':
        # Stress the oldest flat extrapolation and add a separate short PETM test.
        z=np.clip((TICKS-63.8)/2.2,0,1)
        w=((TICKS>=55.7)&(TICKS<56.)).astype(float)
        t+=(4.*z+5.*w)[:,None,None]
        p*=np.exp(-.18*z[:,None,None])
    info=metrics(t,p)
    npp=info['npp_gdm']
    land=matrix(d,'land_'+({'native':'response'}.get(shore,shore)))
    rough=np.clip(matrix(d,'relief_m')/800.,.015,1.)
    sea=matrix(d,'subgrid_sea_m');co2=matrix(d,'co2_50')
    exposed=info['climate_exposed']
    woody=expit(1.05-2.9*exposed+.4*np.log(npp/900.))
    if name=='wooded':
        woody=expit(1.1+logit(woody));npp=npp*.88
    if name=='open':
        woody=expit(logit(woody)-1.1);npp=npp*1.08
    if name=='analogue':woody=1.-analog(t,p)
    if name not in ['analogue','reverse','constant']:
        woody=gaussian_filter1d(woody,1.2,axis=0,mode='nearest')
    out=np.concatenate([t,p,np.stack([npp,woody,rough,land,t.mean(2),p.mean(2),sea,co2],2)],2)
    if name=='reverse':out=scene('historic',shore)[::-1].copy()
    if name=='constant':out=np.broadcast_to(scene('historic',shore).mean(0),out.shape).copy()
    assert out.shape==(NINT,CELLS,len(COLUMNS))
    assert np.isfinite(out).all() and np.min(out[:,:,24:30][:,:,:4])>0.
    return out
@lru_cache(maxsize=8)
def graphs(mode):
    d=pd.read_csv(E/'routes.csv')
    q=np.zeros((len(AGES),CELLS,CELLS))
    for t,age in enumerate(AGES):
        shore={'shelf':-40,'flood':40}.get(mode,0)
        n=8 if mode=='diagonal' else 4
        a=d[(d.shore==shore)&(d.age==age)&(d.neighbours==n)]
        assert len(a)==28
        for r in a.itertuples():
            i=KEYS.index(r.a);j=KEYS.index(r.b)
            if mode=='isolated':k=0.
            elif mode=='free':k=np.exp(-r.geodesic_km/2300.)
            elif r.passable:k=np.exp(-r.cost_km/1850.)*np.exp(-(r.snap_a+r.snap_b)/400.)
            else:k=0.
            q[t,i,j]=q[t,j,i]=k
    assert np.isfinite(q).all()
    return q
def routes(mode='native',emigration=.04,clock=1,scenario='historic',subset=None):
    g=graphs(mode)
    # Selection epochs are indexed, not dated migration events.
    i=np.argmin(abs(AGES[None,:]-TICKS[:,None]),axis=1)
    w=g[i].copy()
    if scenario=='reverse':w=w[::-1].copy()
    if subset is not None:w=w[:,subset,:][:,:,subset]
    if scenario=='constant':w=np.broadcast_to(w.mean(0),w.shape).copy()
    W=1.-np.power(1.-emigration,1./clock)
    z=W*w/np.maximum(1.,w.sum(2,keepdims=True))
    diag=np.arange(z.shape[1]);z[:,diag,diag]=1.-z.sum(2)
    assert (z>=0.).all() and np.max(abs(z.sum(2)-1))<1.e-12
    return z
def run():
    HAB.mkdir(exist_ok=True,parents=True)
    a=area_table();a.to_csv(HAB/'surface.csv',index=False)
    print('area',a.area_m2.sum(),armarea(), 'max delta',a.difference.max())
    rows=[];summary=[]
    for name in SCENARIOS:
        v=scene(name)
        for j,region in enumerate(KEYS):
            q=pd.DataFrame(v[:,j],columns=COLUMNS)
            q.insert(0,'region',region);q.insert(0,'age',TICKS);q.insert(0,'scenario',name)
            q['outside_plant_age']=(q.age<1.8)|(q.age>29)
            rows.append(q)
            summary.append(dict(region=region,scenario=name,T=q.temp.mean(),Tmin=v[:,j,:12].min(),Tmax=v[:,j,:12].max(),
                npp=q.npp.mean(),woody=q.woody.mean(),land=q.land.mean(),rough=q.rough.mean()))
    pd.DataFrame(summary).to_csv(HAB/'windows.csv',index=False)
    pd.concat(rows,ignore_index=True).to_csv(HAB/'inputs.csv.gz',index=False,compression=dict(method='gzip',compresslevel=6,mtime=0))
    links=[]
    for mode in ['native','shelf','flood','diagonal','free','isolated']:
        q=routes(mode)
        for i,j in product(range(8),repeat=2):
            links.append(dict(mode=mode,source=KEYS[i],dest=KEYS[j],maximum=np.max(q[:,i,j]),mean=q[:,i,j].mean(),nonzero=np.sum(q[:,i,j]>0)))
    dump(HAB/'dispersal.csv',links)
if __name__=='__main__':run()