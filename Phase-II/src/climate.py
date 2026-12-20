"""BB. Physical reference, climate scenarios and geographic checks. No impact model.

Native stage bins are retained. Sampling this table every 250 kyr does not
resolve changes in FOAM between four snapshots, or within a PhanDA stage.
"""
from palaeo import *
import foam,io
from scipy.interpolate import interp1d
from scipy.special import expit
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
DELTA=.25
TICKS=np.arange(66.-DELTA/2,0,-DELTA)
def stage_csv(name):return T/('ltg_'+name.replace('/','&').replace(' ','')+'.csv')
@lru_cache(maxsize=1)
def stages():
    u=pd.read_csv(T/'PhanDA_gmst.csv').iloc[:23].copy()
    assert np.allclose(u.LowerAge.values[:-1],u.UpperAge.values[1:])
    z=[pd.read_csv(stage_csv(n)).sort_values('Latitude') for n in u.Stage]
    lat=z[0].Latitude.to_numpy()
    assert all(np.allclose(lat,v.Latitude) for v in z)
    return u,lat,np.stack([v.iloc[:,1:].to_numpy() for v in z])
def sat(t,y,p='50',discrete=False):
    """Reconstruct zonal surface air estimates at current latitude."""
    t,y=np.broadcast_arrays(np.asarray(t),np.asarray(y))
    w,grid,g=stages()
    native=np.searchsorted(w.LowerAge.values,t,side='left').clip(0,len(w)-1)
    # Age order in file is younger to older. Keep the PETM as a short
    # discrete slice; do not spread an excursion across 5 Myr.
    pi=['05','16','50','84','95'].index(p)
    ids=np.flatnonzero(w.Stage.values!='PETM')
    k=w.AverageAge.to_numpy()[ids]
    b=np.searchsorted(k,t).clip(1,len(k)-1)
    h=((t-k[b-1])/(k[b]-k[b-1])).clip(0,1)
    a0=np.where((native==19)|discrete,native,ids[b-1])
    a1=np.where((native==19)|discrete,native,ids[b])
    f=np.searchsorted(grid,y).clip(1,len(grid)-1)
    rel=((y-grid[f-1])/(grid[f]-grid[f-1])).clip(0,1)
    def at(idx):return (1-rel)*g[idx,f-1,pi]+rel*g[idx,f,pi]
    def mix(v):return (1-h)*v[a0]+h*v[a1]
    return native,(1-h)*at(a0)+h*at(a1),mix(w['GMST_'+p].values),mix(w['CO2_'+p].values)
def miami(mat,p):
    return np.minimum(3000*expit(.119*mat-1.315),-3000*np.expm1(-.000664*np.maximum(p,0.)))
@lru_cache(maxsize=8)
def air_months(t):
    d=foam.read(t)
    x,y=np.meshgrid(d['lon'],d['lat'],indexing='ij')
    mask=(d['topo']<1e20)&(d['area']>0)&(d['area']<1e20)
    u=d['precip'][mask];w=d['tssub1'][mask]
    assert np.max(u)<100 and np.min(u)>=0 and np.max(abs(w))<100
    act=mask.sum()
    # Conservative anomaly vs all FOAM land at the same nominal latitude.
    v=np.where(mask,d['tssub1'].mean(-1),np.nan)
    mean=np.nansum(v,axis=0)/np.maximum(np.sum(mask,axis=0),1)
    return cKDTree(sphere(x[mask],y[mask])),u,w,d['area'][mask],d['topo'][mask],mean[np.where(mask)[1]],d['koppen'][mask]
def climate_at(t,lon,lat,spread=320.):
    """Nearest 25 dry cells, with area × Gaussian weights. t is a FOAM time."""
    q=sphere(np.atleast_1d(lon),np.atleast_1d(lat))
    tree,P,S,A,H,U,K=air_months(t)
    d,k=tree.query(q,25);d=km(d)
    weights=A[k]*np.exp(-.5*((d/spread)**2-(d[:,0:1]/spread)**2))
    w=weights/weights.sum(1,keepdims=True)
    def avg(v):return np.einsum('ij,ij...->i...',w,v[k])
    pm=avg(P);s=avg(S);swing=s-s.mean(1,keepdims=True)
    D=pd.DataFrame(dict(age=t,query_lon=lon,query_lat=lat,nearest_grid_km=d[:,0],mean_grid_km=(w*d).sum(1),
        effective_cells=1/np.sum(w*w,1),alt_m=avg(H),modal_cell_kg=K[k[:,0]],map_mm=pm.mean(1)*365.,
        soil_C=s.mean(1),soil_anom_C=s.mean(1)-avg(U),soil_range_C=np.ptp(s,axis=1),
        precip_cv=pm.std(1)/np.maximum(pm.mean(1),1.e-8),annual_hydric_deficit_mm=(np.maximum(0.,avg(S)*0+2*np.maximum(s,0.)-pm*365/12)).sum(1)))
    for j in range(12):
        D['mm_day_'+str(j+1)]=pm[:,j]
        D['soil_anom_month_'+str(j+1)]=swing[:,j]
    return D
def local_input():
    rows=[]
    for age in foam.AGES:
        pos=positions(age)
        z=climate_at(age,*pos.T);z.insert(0,'region',KEYS)
        rows.append(z)
    return pd.concat(rows,ignore_index=True)
def readmarine(path,x,y):
    s=path.read_text(encoding='utf-8').split('*/')[-1].strip()
    v=pd.read_csv(io.StringIO(s),sep='\t').iloc[:,[x,y]]
    v.columns=['age','value'];v=v.dropna()
    return v.groupby('age').value.mean().reset_index()
@lru_cache(maxsize=1)
def chron():
    sea=readmarine(T/'miller_long.tsv',3,-1);smooth=readmarine(T/'miller_sea.tsv',0,1)
    for z in (sea,smooth):z['age']/=1e3
    carb=readmarine(RAW/'cenogrid.tsv',4,-2);oxy=readmarine(RAW/'cenogrid.tsv',4,-1)
    # Average the piecewise linear trace across each quarter-Myr. Include
    # knots rather than giving dense parts of the record greater weight.
    def avg(a,t,dx):
        lo,hi=max(0.,t-dx/2),min(66.,t+dx/2)
        g=np.r_[lo,a.age[(a.age>lo)&(a.age<hi)],hi]
        return np.trapezoid(np.interp(g,a.age,a.value),g)/(hi-lo)
    rows=[]
    for t in np.r_[66,TICKS,0.]:
        h=sea[(sea.age>=t-DELTA/2)&(sea.age<t+DELTA/2)]
        rows.append(dict(age=t,sea_m=avg(sea,t,DELTA),sea_native_n=len(h),sea_smooth_m=np.interp(t,smooth.age,smooth.value,left=np.nan,right=np.nan),
          sea_trend_m=avg(sea,t,5.),carbon=avg(carb,t,DELTA),oxygen=avg(oxy,t,DELTA)))
    a=pd.DataFrame(rows)
    a['subgrid_sea_m']=a.sea_m-a.sea_trend_m
    return a
def build(inputs,graph):
    groups=[]
    A=chron();Y=A.age.values
    stage=stages()[0]
    for i,key in enumerate(KEYS):
        B=A.copy()
        B.insert(0,'region',key)
        lon,lat=np.stack([locate(*AREAS[i][3:],t) for t in Y]).T
        B['lon']=lon;B['lat']=lat
        B['older_than_foam']=Y>60
        z=inputs[inputs.region==key].sort_values('age')
        for metric in ['map_mm','soil_C','soil_anom_C','soil_range_C','precip_cv','nearest_grid_km','mean_grid_km']:
            B[metric]=np.interp(Y,z.age,z[metric])
        for percentile in ['16','50','84']:
            ii,a,m,c=sat(Y,lat,percentile)
            B['zone_'+percentile]=a
            B['gmst_'+percentile]=m
            B['co2_'+percentile]=c
        B['zone_binned']=sat(Y,lat,discrete=True)[1]
        B['stage']=stage.Stage.values[ii]
        # Partial anomaly bounded to avoid substituting topsoil for air.
        B['mat_C']=B.zone_50+.5*B.soil_anom_C.clip(-8,8)
        B['cold_C']=B.mat_C+B.age*0
        swing=np.stack([np.interp(Y,z.age,z['soil_anom_month_'+str(j)]) for j in range(1,13)],1)
        mm=np.stack([np.interp(Y,z.age,z['mm_day_'+str(j)]) for j in range(1,13)],1)*365/12
        seasonal=B.mat_C.values[:,None]+.8*swing
        B['cold_C']=np.min(seasonal,axis=1)
        B['hot_C']=np.max(seasonal,axis=1)
        B['dry_months']=np.sum(mm<2*np.maximum(seasonal,0.),1)
        B['frost_months']=np.sum(seasonal<0.,1)
        B['moisture_gap']=np.maximum(0.,2*np.maximum(seasonal,0.)-mm).sum(1)
        B['npp_gdm']=miami(B.mat_C,B.map_mm)
        B['npp_low']=miami(B.zone_16+.5*B.soil_anom_C.clip(-8,8),.72*B.map_mm)
        B['npp_high']=miami(B.zone_84+.5*B.soil_anom_C.clip(-8,8),1.35*B.map_mm)
        for sh,name in [(-40,'shelf'),(0,'native'),(40,'flood')]:
            d=graph[(graph.shore==sh)&(graph.region==key)].sort_values('age')
            B['land_'+name]=np.interp(Y,d.age,d.land_fraction)
            if sh==0:
                for col in ['elev_m','relief_m']:
                    B[col]=np.interp(Y,d.age,d[col])
        f=(B.subgrid_sea_m/40.).clip(-1,1)
        B['land_response']=B.land_native+np.abs(f)*(np.where(f<0,B.land_shelf,B.land_flood)-B.land_native)
        # Exploratory a priori index of open exposure from dryness and cold.
        B['climate_exposed']=expit(-2.+.0050*B.moisture_gap+.18*B.dry_months+.20*B.frost_months+.5*B.precip_cv)
        B['soil_residual_C']=B.soil_C-B.mat_C
        groups.append(B)
    out=pd.concat(groups,ignore_index=True)
    assert np.isfinite(out.drop(columns=['sea_smooth_m']).select_dtypes(include='number')).all().all()
    assert np.all((out.npp_low<=out.npp_gdm)&(out.npp_gdm<=out.npp_high))
    return out
def run():
    a=local_input();a.to_csv(E/'foam_samples.csv',index=False)
    b=build(a,pd.read_csv(E/'geography.csv'))
    b.to_csv(E/'environment.csv',index=False)
    C=chron();w=stages()[0]
    C['gmst_interp']=sat(C.age.values,0.)[2]
    C['gmst_native']=sat(C.age.values,0.,discrete=True)[2]
    C.to_csv(E/'chronology.csv',index=False)
    print('Pohl cells',len(a),'distance range km',a.nearest_grid_km.min(),a.nearest_grid_km.max())
    print('time-window states',len(b),'ranges',b[['mat_C','cold_C','hot_C','map_mm','npp_gdm','land_native','climate_exposed']].agg(['min','max']).round(2).to_string())
    print('sea records n=0',sum(C.sea_native_n==0),'correlation in overlap',C.sea_m.corr(C.sea_smooth_m))
    print(b[b.region=='Plains'].iloc[[0,40,105,184,-1]][['age','lat','mat_C','cold_C','hot_C','map_mm','npp_gdm','climate_exposed']].round(2).to_string(index=False))
if __name__=='__main__':run()