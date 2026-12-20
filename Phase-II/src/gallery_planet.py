"""Routes, relief, and forcing data for the offline globe.
The regional climate fields and the graph used for recruitment have different clocks.
The archived cost graph takes precedence over any drawn interpolation.
"""
import numpy as np,pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from palaeo import AREAS,KEYS,E,EARTH,RANGE,sphere,dem,positions,mapgrid,distance,km
from habitat import TICKS,AGES,scene,routes,COLUMNS
from io_apex import ROOT,sha,put,Path
import os,base64,json
LIB=Path(os.environ['APEX_LIB'])
WEB=LIB/'Web'
DATA=ROOT/'lab/data'
for p in [DATA,WEB]:p.mkdir(exist_ok=True,parents=True)
def save_js(f,variable,doc):
    s=json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    f.write_text('window.'+variable+'='+s+';\n',encoding='utf8')
    return dict(name=f.name,bytes=f.stat().st_size,sha256=sha(f))
def blob(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode('ascii')
def strings(k):
    return [dict(id=u,en=v,zh=w,plate=z,anchor=[x,y]) for u,v,w,x,y,z in k]
def trace(t,land,book):
    z=dem(t)
    xx,yy,vec,area=mapgrid()
    yes=(yy>=5)&(yy<=83)&(z>0.)
    loc=positions(t)
    cells=np.c_[xx[yes],yy[yes]]
    elev=z[yes]
    ids=np.full(xx.shape,-1,dtype='i4')
    ids[yes]=np.arange(len(cells))
    q=cKDTree(vec[yes])
    miss,target=q.query(sphere(*loc.T))
    # Rebuild using two-way edges, starting from the opposite neighbour.
    pairs=[]
    for axis in (1,0):
        y=np.roll(ids,-1,axis=axis)
        ok=(ids>=0)&(y>=0)
        pairs.append(np.c_[ids[ok],y[ok]])
    A,B=np.vstack(pairs).T
    d=distance(vec[yes][A],vec[yes][B])
    w=d*(1.+.30*np.maximum(0.,(elev[A]+elev[B])/2000.-1.))+.06*np.abs(elev[A]-elev[B])
    g=csr_matrix((w,(A,B)),shape=(len(cells),len(cells)))
    dist,parents=dijkstra(g,directed=False,indices=target,return_predecessors=True)
    pairs=[];diff=[];route_diff=[]
    for k in book.itertuples():
        i=KEYS.index(k.a);j=KEYS.index(k.b)
        cost=dist[i,target[j]]
        valid=int(np.isfinite(cost) and km(max(miss[i],miss[j]))<=RANGE)
        assert valid==k.passable
        if not valid:continue
        diff.append(abs(cost-k.cost_km))
        cur=target[j];way=[int(cur)]
        while cur!=target[i]:
            cur=parents[i,cur]
            assert cur>=0 and len(way)<3600
            way.append(int(cur))
        path=cells[way][::-1]
        u=sphere(*path.T)
        dd=distance(u[:-1],u[1:]);h=elev[way][::-1]
        registered=(dd*(1.+.30*np.maximum(0.,(h[:-1]+h[1:])/2000.-1.))+.06*np.abs(np.diff(h))).sum()
        route_diff.append(abs(k.cost_km-registered))
        assert np.max(abs(np.diff(path[:,1])))<=1 and np.all(h>0)
        assert np.all(np.abs((np.diff(path[:,0])+180)%360-180)+np.abs(np.diff(path[:,1]))==1)
        pairs.append([i,j,round(cost,4),path.ravel().tolist()])
    np.testing.assert_allclose(loc,land[['lon','lat']].values,atol=1.e-9)
    np.testing.assert_allclose(cells[target],land[['dry_lon','dry_lat']].values,atol=1.e-9)
    compressed=np.rint(z).astype('<i2')
    assert np.array_equal(compressed>0,z>0.)
    reg=dict(age=int(t),origins=loc.round(5).tolist(),sites=cells[target].tolist(),
             snap=km(miss).round(3).tolist(),paths=pairs,heights=blob(compressed))
    report=dict(age=int(t),passable=len(pairs),largest_cost_error=max(diff),largest_line_error=max(route_diff),
                land_cells=int((z>0.).sum()),max_height_rounding_m=float(np.max(abs(z-compressed))))
    return reg,report
def earth():
    geo=pd.read_csv(E/'geography.csv');roads=pd.read_csv(E/'routes.csv')
    geo=geo[geo.shore==0.]
    roads=roads[(roads.shore==0.)&(roads.neighbours==4)]
    maps=[];check=[]
    for t in AGES:
        rows=geo[geo.age==t].set_index('region').loc[list(KEYS)]
        q,r=trace(t,rows,roads[roads.age==t])
        maps.append(q);check.append(r)
    descriptor=dict(metadata=dict(grid=[181,360],lat=[-90,90],lon=[-180,179],units='m',
        footprint_km=RANGE,radius_km=EARTH,sampling='nearest sampled age for passable routes, four orthogonal neighbours',
        source='Scotese & Wright (2018), PALEOMAP PaleoDEM. CC BY 4.0. DOI 10.5281/zenodo.5460860',
        changes='duplicate longitude removed, displayed heights rounded to metres. Costs and dry mask use native heights.'),
        regions=strings(AREAS),epochs=maps)
    manifest=save_js(WEB/'planet.js','APX_PLANET',descriptor)
    assert max(z['largest_line_error'] for z in check)<1.e-6
    print('maps',manifest,'roads',sum(u['passable'] for u in check),'maximum cost delta',max(u['largest_line_error'] for u in check),flush=True)
    put(LIB/'Validation/planet.json',dict(web=manifest,checks=check))
def environment():
    chron=pd.read_csv(E/'chronology.csv').set_index('age').loc[TICKS]
    geo=pd.read_csv(E/'seasonal.csv')
    names=['lon','lat','mat_C','co2_50','zone_16','zone_84','nearest_km','land_response','radius_km','sd_mat_C','sd_precip_mm','extrapolated']
    names=[k for k in names if k in geo]
    selected=np.array([geo[geo.region==k].set_index('age').loc[TICKS,names].to_numpy(dtype='d') for k in KEYS]).transpose(1,0,2)
    clocks=['gmst_interp','sea_m','sea_native_n','subgrid_sea_m','oxygen','carbon']
    f=chron[clocks].to_numpy()
    idx=np.argmin(abs(AGES[None,:]-TICKS[:,None]),1)
    assert (np.abs(AGES[idx]-TICKS)<=2.5).all()
    series={}
    for name in ('historic','open','wooded','dry','wet','early','constant','reverse','damped'):
        s=scene(name)
        e=s[:,:,[28,29,24,25,27,26,31]]
        series[name]=dict(annual=e.round(5).tolist(),temp_min=s[:,:,:12].min(2).round(3).tolist(),
            temp_max=s[:,:,:12].max(2).round(3).tolist())
    control=routes()
    valid=control>0.
    assert np.max(abs(control.sum(-1)-1.))<1.e-12
    fields=[COLUMNS[k] for k in [28,29,24,25,27,26,31]]
    units=['degC','mm per month','g dry matter m-2 yr-1','fraction','fraction','relative','ppm']
    data=dict(ages=TICKS.tolist(),maps=idx.tolist(),history=f.round(5).tolist(),historyFields=clocks,spaceFields=names,
        moving=selected.round(6).tolist(),fields=fields,unit=units,forcing=series,
        routes={k:routes(mode=k).round(11).tolist() for k in ['native','free']}|{'constant':routes(scenario='constant')[0].round(11).tolist()},climate_length=264)
    print('climate',save_js(DATA/'climate.js','APX_CLIMATE',data),flush=True)
if __name__=='__main__':earth();environment()
