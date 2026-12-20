"""BB. Eight moving sample windows, surface costs and reachability."""
from traits_io import *
import math,re
import numpy as np,pandas as pd
from functools import lru_cache
from scipy.spatial.transform import Rotation,Slerp
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from lxml import etree as ET
E=OUT/'earth'
AREAS=[
 ('Plains','Northern Great Plains','北部大平原',-106,47,101),
 ('South','Southern Interior','南部内陆',-100,33,101),
 ('East','Eastern North America','北美东部',-84,38,101),
 ('Alberta','Alberta','艾伯塔',-113,55,101),
 ('Mackenzie','Lower Mackenzie','麦肯齐河下游',-128,65,101),
 ('Alaska','Interior Alaska','阿拉斯加内陆',-147,65,123),
 ('Siberia','Eastern Siberia','西伯利亚东部',142,64,401),
 ('Amur','Amur region','黑龙江流域',126,46,628)]
KEYS=tuple(v[0] for v in AREAS)
AGES=np.arange(0,71,5)
EARTH=6371.
RANGE=650.
def sphere(lon,lat):
    a,b=np.deg2rad(lon),np.deg2rad(lat)
    return np.stack([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)],-1)
def radial(v):
    return np.rad2deg(np.stack([np.arctan2(v[...,1],v[...,0]),np.arctan2(v[...,2],np.hypot(v[...,0],v[...,1]))],-1))
def km(d):return 2*EARTH*np.arcsin(np.clip(d/2.,0.,1.))
def distance(p,q):return km(np.linalg.norm(p-q,axis=-1))
@lru_cache(maxsize=1)
def polygons():
    from shapely.geometry import Polygon
    s=ET.parse(str(T/'PALEOMAP_PlatePolygons.gpml'),parser=ET.XMLParser(no_network=True,resolve_entities=False)).getroot()
    a=[]
    for elem in s:
        plate=elem.findtext('.//{*}reconstructionPlateId//{*}value')
        if not plate:continue
        life=elem.findall('.//{*}timePosition')
        def yr(t,sub):
            try:return float(t.text)
            except (TypeError,ValueError):return sub
        start=yr(life[0],1e4) if life else 1e4
        end=yr(life[1],0.) if len(life)>1 else 0.
        for ring in elem.findall('.//{*}posList'):
            xy=np.fromstring(ring.text,sep=' ').reshape(-1,2)
            if len(xy)<4:continue
            x=np.rad2deg(np.unwrap(np.deg2rad(xy[:,1])))
            shape=Polygon(np.c_[x,xy[:,0]])
            a.append((int(plate),x.mean(),start,end,shape))
    return a
def determine(x,y):
    from shapely.geometry import Point
    return [(i,o,e) for i,xc,o,e,s in polygons() if s.contains(Point(x+360*round((xc-x)/360),y))]
@lru_cache(maxsize=1)
def poles():
    a={}
    for s in (T/'PALEOMAP_PlateModel.rot').read_text(encoding='utf-8',errors='replace').splitlines():
        z=s.split('!',1)[0].split()
        if len(z)<6:continue
        try:p,t,y,x,w,h=map(float,z[:6])
        except ValueError:continue
        if p==999:continue
        a.setdefault(int(p),{}).setdefault(int(h),[]).append((t,y,x,w))
    return a
@lru_cache(maxsize=64)
def polar(p,h):
    r=sorted(poles()[p][h])
    t,y,x,v=np.array(r).T
    assert np.all(np.diff(t)>0),p
    return Slerp(t,Rotation.from_rotvec(sphere(x,y)*v[:,None],degrees=True))
@lru_cache(maxsize=48000)
def rotation(p,age):
    if p==0:return Rotation.identity()
    for h,w in poles()[p].items():
        z=[v[0] for v in w]
        if min(z)-1e-8<=age<=max(z)+1e-8:
            return rotation(h,age)*polar(p,h)(float(np.clip(age,min(z),max(z))))
    raise ValueError((p,age))
def locate(lon,lat,plate,age):
    return radial(rotation(int(plate),float(age)).apply(sphere(lon,lat)))
def positions(age):
    return np.array([locate(x,y,p,age) for k,_,_,x,y,p in AREAS])
@lru_cache(maxsize=18)
def dem(age):
    import h5py
    file=list(T.glob('*_'+str(int(age))+'Ma.nc'))
    assert len(file)==1 and int(age)==age
    with h5py.File(file[0],'r') as f:
        assert np.allclose(f['lat'][:],np.arange(-90,91))
        assert np.allclose(f['lon'][:],np.arange(-180,181))
        z=f['z'][:].astype(float)
    assert z.shape==(181,361) and np.isfinite(z).all()
    return z[:,:360]
@lru_cache(maxsize=1)
def mapgrid():
    x,y=np.meshgrid(np.arange(-180,180),np.arange(-90,91))
    A=np.cos(np.deg2rad(y))*(np.pi*EARTH/180.)**2
    return x,y,sphere(x,y),A
def paths(z,age,sea=0.,eight=False):
    # Nodes between 5° N and 83° N. No cross-pole shortcuts.
    x,y,v,ar=mapgrid()
    live=(z>sea)&(y>=5)&(y<=83)
    ind=np.full(x.shape,-1,int);n=int(live.sum())
    ind[live]=np.arange(n)
    vdry=v[live]
    Q=cKDTree(vdry)
    loc=positions(age)
    o=sphere(*loc.T)
    delta,ix=Q.query(o)
    edges=[];cost=[];physical=[]
    dirs=[(0,1),(1,0)]+([(1,-1),(1,1)] if eight else [])
    for d,u in dirs:
        flip=lambda a:np.roll(a,(d,u),axis=(0,1))
        g=live&flip(live)
        if d and u:g=g&(np.roll(live,d,0)|np.roll(live,u,1))
        a=ind[g];b=flip(ind)[g]
        dist=distance(vdry[a],vdry[b])
        # Costs expressed as equivalent horizontal km. A 1 km rise adds 60 km,
        # and travelling above 1 km incurs an additional altitude cost.
        dz=abs(z[g]-flip(z)[g]);elev=.5*(z[g]+flip(z)[g])
        edges.append((a,b));physical.append(dist)
        cost.append(dist*(1+.30*np.maximum(0.,elev/1000.-1.))+.06*dz)
    i,j=[np.concatenate(t) for t in zip(*edges)]
    def solve(values):
        graph=csr_matrix((np.concatenate(values),(i,j)),shape=(n,n))
        return dijkstra(graph,directed=False,indices=ix)[:,ix]
    D=solve(cost);K=solve(physical)
    assert np.allclose(D,D.T) and np.allclose(K,K.T)
    assert ((D+1e-7>=K)|np.isinf(D)).all()
    crow=distance(o[:,None],o[None,:])
    rows=[]
    for a,t in enumerate(AREAS):
        p=distance(v,o[a])
        disc=p<=RANGE
        # Regional rather than point covariates. Land fraction within a 650 km cap.
        land=disc&(z>sea)
        frac=float(ar[land].sum()/ar[disc].sum())
        ww=ar[land];d=ww.sum()
        zbar=np.average(z[land],weights=ww) if d>0 else np.nan
        slope=np.sqrt(np.average((z[land]-zbar)**2,weights=ww)) if d>0 else np.nan
        snapped=radial(vdry[ix[a]])
        rows.append(dict(region=t[0],age=age,shore=sea,lon=loc[a,0],lat=loc[a,1],
            dry_lon=snapped[0],dry_lat=snapped[1],snap_km=km(delta[a]),on_land=int(z[np.unravel_index(p.argmin(),p.shape)]>sea),
            land_fraction=frac,dry_area_km2=d,elev_m=zbar,relief_m=slope))
    return rows,[dict(age=age,shore=sea,neighbours=8 if eight else 4,a=KEYS[i],b=KEYS[j],geodesic_km=crow[i,j],
                 passable=int(np.isfinite(D[i,j]) and km(delta[i])<=RANGE and km(delta[j])<=RANGE),
                 path_km=K[i,j],cost_km=D[i,j],snap_a=km(delta[i]),snap_b=km(delta[j]))
                 for i in range(len(o)) for j in range(i+1,len(o))]
def provenance():
    anchor=[]
    for id,en,zh,x,y,p in AREAS:
        hit=determine(x,y)
        assert len(hit)==1 and p==hit[0][0] and hit[0][1]>=70 and hit[0][2]<=0,(id,hit)
        assert np.max(np.abs(locate(x,y,p,0)-np.r_[x,y]))<1e-9
        ck=max(np.max(abs(rotation(p,t).inv().apply(sphere(*locate(x,y,p,t)))-sphere(x,y))) for t in np.arange(0,70.05,.25))
        anchor.append(dict(id=id,english=en,chinese=zh,lon=x,lat=y,plate=p,active_start=hit[0][1],active_end=hit[0][2],round_trip=ck))
    return anchor
def run():
    E.mkdir(parents=True,exist_ok=True);dump(E/'windows.csv',provenance())
    rows=[];edges=[]
    for age in AGES:
        for u in [-40.,0.,40.]:
            r,g=paths(dem(age),age,u)
            rows.extend(r);edges.extend(g)
        edges.extend(paths(dem(age),age,0.,True)[1])
    v=pd.DataFrame(rows);links=pd.DataFrame(edges)
    v.to_csv(E/'geography.csv',index=False)
    links.to_csv(E/'routes.csv',index=False)
    for k in [-40,0,40]:
        a=links.query("shore==@k & neighbours==4 & a=='Alaska' & b=='Siberia'")
        print('Alaska - Siberia',k,'potential links',a[a.passable==1].age.to_list())
    print('Native distribution',v[v.shore==0].groupby('region')[['snap_km','land_fraction','elev_m','relief_m']].mean().round(2))
    print('max km snap',v.snap_km.max(),'empty caps',sum(v.dry_area_km2==0))
if __name__=='__main__':run()