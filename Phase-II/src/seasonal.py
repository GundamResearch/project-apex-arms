"""BB2. HadCM3L-C climate, topography overlay and regional time series."""
from climate import *
import h5py
HAD=next(T.glob('Dataset_S5_HadCM3L-C*.nc'))
@lru_cache
def times():
    with h5py.File(HAD,'r') as z:return z['time'][:]
def extract(z,i):
    X,Y=np.meshgrid(z['lon'][:],z['lat'][:])
    C=z['koppen_1level'][i]
    U=[]
    for k in ('temperature','precipitation'):
        y=z[k];v=y[i];vw=v.astype(float)
        a,b=y.attrs['valid_range']
        ok=(v!=int(y.attrs['_FillValue'][0]))&(v>=a)&(v<=b)
        vw[~ok]=np.nan
        u=vw*float(y.attrs['scale_factor'][0])+float(y.attrs['add_offset'][0])
        U.append(u.transpose(1,2,0))
    return X,Y,C,U[0],U[1]
def category(a,b,lat):
    """Approximate first-level Köppen groups without using stored flags."""
    cold=np.min(a,axis=-1);hot=np.max(a,axis=-1)
    T=a.mean(-1);P=b.sum(-1)
    ratio=b[...,3:9].sum(-1)/np.maximum(P,1.e-10)
    summer=np.where(lat<0.,1-ratio,ratio)
    boundary=10*(2*T+np.where(summer>=.7,28,np.where(summer<=.3,0,14)))
    y=np.select([P<boundary,cold>=18,hot<10,cold>0],[2,1,5,3],default=4)
    return np.where(np.isfinite(P+T),y,-128)
def measure(a,b):
    return (a&b).sum()/max(1,(a|b).sum())
def check(z,i,u):
    t=times()[i]
    x,y,c,a,b=u
    valid=(c>0)&(c<6)
    wet=(np.isfinite(a).all(2)&np.isfinite(b).all(2))
    cal=category(a,b,y)
    raw=wet
    ok=valid&wet
    wet=ok
    w=[]
    for h in [-1,1]:
        k=(y*h>26)&(y*h<62)&wet
        w.append(float(np.nanmean((a[:,:,6]-a[:,:,0])[k])))
    # Binary map overlap is a diagnostic, not a claim of equality of coastal resolution.
    tm=AGES[np.argmin(abs(AGES-t))]
    F=dem(tm)
    ref=F[np.rint(y+90).astype(int),np.rint(x+180).astype(int)%360]>0
    return dict(t=t,other_grid_age=tm,cells=x.size,land=wet.sum(),flags=valid.sum(),marine_not_null=np.sum(raw&~valid),either_missing=np.sum((~raw)&valid),
        mean_T=a[wet].mean(),mean_P=b[wet].sum(1).mean(),jul_minus_jan_s=w[0],jul_minus_jan_n=w[1],
        overlap=measure(ref,wet),flipped=measure(ref,wet[::-1]),antipode=measure(ref,wet[::-1,::-1]),
        koppen_exact=int((cal[ok]==c[ok]).sum()),comparable=ok.sum(),koppen_match=(cal[ok]==c[ok]).mean(),
        above60=int(np.sum(a[wet]>60)),extremeP=int(np.sum(b[wet]>=2999.9)),low_T=a[wet].min(),high_T=a[wet].max(),low_P=b[wet].min(),high_P=b[wet].max(),
        dry_class=(c[ok]==2).mean(),estimated_dry=(cal[ok]==2).mean())
def metrics(a,b):
    cold=np.min(a,-1);hot=np.max(a,-1);air=np.mean(a,-1)
    p=b.sum(-1)
    cv=np.std(b,-1)/np.maximum(.01,np.mean(b,-1))
    gap=np.maximum(0.,2*np.maximum(a,0.)-b).sum(-1)
    dry=np.sum(b<2*np.maximum(a,0.),axis=-1)
    frost=np.sum(a<0.,axis=-1)
    exp=expit(-2.+.005*gap+.18*dry+.2*frost+.5*cv)
    return dict(mat_C=air,cold_C=cold,hot_C=hot,map_mm=p,precip_cv=cv,dry_months=dry,frost_months=frost,
           moisture_gap=gap,climate_exposed=exp,npp_gdm=miami(air,p),dry_Q=np.min(np.stack([b[...,[(i+j)%12 for j in range(3)]].sum(axis=-1) for i in range(12)]),axis=0))
def table(a,b):
    a,b=np.asarray(a),np.asarray(b)
    assert a.shape==b.shape and a.ndim==2 and a.shape[-1]==12
    q=pd.DataFrame(metrics(a,b))
    for i in range(12):
        q[f't{i+1}']=a[:,i];q[f'p{i+1}']=b[:,i]
    return q
def collect(age,u):
    x,y,kg,a,b=u
    ok=np.isfinite(a).all(2)&np.isfinite(b).all(2)&(kg>0)&(kg<6)
    xx,yy=x[ok],y[ok];ta,pa=a[ok],b[ok]
    dry=sphere(xx,yy)
    K=cKDTree(dry)
    pts=positions(age)
    out=[]
    for id,(lon,lat) in enumerate(pts):
        pos=sphere(lon,lat)
        v=K.query_ball_point(pos,2*np.sin(RANGE/(2*EARTH)))
        if not len(v):raise ValueError((age,id,'no land inside cap'))
        d=distance(pos,dry[v])
        mass=np.cos(np.deg2rad(yy[v]))
        for sigma in [65.,220.]:
            w=mass*np.exp(-.5*(d/sigma)**2);w/=w.sum()
            def blend(x):return w@x
            t=ta[v];p=pa[v]
            m=table(blend(t)[None,:],blend(p)[None,:])
            m.insert(0,'region',KEYS[id]);m.insert(1,'age',age);m.insert(2,'sigma',sigma)
            m['lon']=lon;m['lat']=lat;m['n']=len(v);m['ess']=1/(w@w);m['radius_km']=w@d;m['nearest_km']=d.min()
            m['sd_mat_C']=np.sqrt(w@((t.mean(1)-(w@t.mean(1)))**2))
            m['sd_precip_mm']=np.sqrt(w@((p.sum(1)-(w@p.sum(1)))**2))
            m['max_raw_month_C']=np.max(t);m['min_raw_month_C']=np.min(t);m['max_raw_month_mm']=np.max(p)
            for k in range(1,6):m['kg_'+str(k)]=w@(kg[ok][v]==k)
            out.append(m)
    return pd.concat(out,ignore_index=True)
def cycle(d,sigma=220.):
    bb=pd.read_csv(E/'environment.csv')
    z=[]
    for key in KEYS:
        source=d.query('region==@key and sigma==@sigma').sort_values('age')
        a=bb.query('region==@key').reset_index(drop=True)
        t=a.age.to_numpy()
        def field(name):return np.interp(t,source.age,source[name])
        def twelve(name):return np.stack([field(name+str(i+1)) for i in range(12)],1)
        v=table(twelve('t'),twelve('p'))
        for name in ['region','age','stage','lon','lat','sea_m','subgrid_sea_m','land_native','land_response',
         'land_flood','land_shelf','relief_m','gmst_50','co2_50','zone_50','zone_16','zone_84','carbon','oxygen']:
            v[name]=a[name]
        for name in ('mat_C','hot_C','cold_C','map_mm','npp_gdm','climate_exposed'):v['first_'+name]=a[name]
        for name in ('radius_km','nearest_km','sd_mat_C','sd_precip_mm'):v[name]=field(name)
        v['extrapolated']=(t<source.age.min())|(t>source.age.max())
        v['is_petm']=a.stage=='PETM'
        v['sigma']=sigma
        z.append(v)
    return pd.concat(z,ignore_index=True)
def run():
    E.mkdir(parents=True,exist_ok=True);rows=[];meta=[]
    with h5py.File(HAD,'r') as z:
        assert np.all(np.arange(1,13)==z['month'][:])
        assert (np.diff(z['lat'][:])>0).all() and (np.diff(z['lon'][:])>0).all()
        for i,t in enumerate(times()):
            data=extract(z,i)
            meta.append(check(z,i,data))
            rows.append(collect(t,data))
    F=pd.DataFrame(meta);F.to_csv(E/'climate_integrity.csv',index=False)
    print(F[['overlap','flipped','jul_minus_jan_n','jul_minus_jan_s','koppen_match','either_missing','high_T','low_T','high_P']].agg(['min','max']).round(3))
    assert ((F.overlap>F.flipped)&(F.jul_minus_jan_n>0)&(F.jul_minus_jan_s<0)).all()
    q=pd.concat(rows,ignore_index=True);q.to_csv(E/'hadcm3.csv',index=False)
    p=cycle(q);p.to_csv(E/'seasonal.csv',index=False)
    cycle(q[~np.isclose(q.age,57.6)]).to_csv(E/'without_57_6.csv',index=False)
    cycle(q,65.).to_csv(E/'small_window.csv',index=False)
    print(p.loc[p.region=='Plains'].iloc[[0,40,105,184,-1]][['age','lat','mat_C','cold_C','hot_C','map_mm','npp_gdm','climate_exposed']].round(2).to_string(index=False))
    print('distances',q.nearest_km.max(),'T',p.mat_C.min(),p.mat_C.max(),'P',p.map_mm.min(),p.map_mm.max())
    print('different input reconstructions',[(u,p[u].corr(p['first_'+u]),abs(p[u]-p['first_'+u]).mean()) for u in ('mat_C','map_mm','npp_gdm','climate_exposed')])
if __name__=='__main__':run()