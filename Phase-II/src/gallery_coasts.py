"""Earth reader extension. Display registered coastal outlines and benchmark the local solver.
Clip away sector bounding lines. No modification of the migration or environmental data.
"""
from gallery_planet import *
from shorelines import sector
import shapely as S
def parts(p):
    if p.is_empty:return []
    if p.geom_type=='LineString':
        b=np.array(p.coords)
        return [np.round(b.ravel(),5).tolist()]
    if hasattr(p,'geoms'):return sum([parts(s) for s in p.geoms],[])
    return []
def run():
    b=pd.read_csv(E/'coast_vectors.csv').set_index('age')
    z=pd.read_csv(E/'gateway.csv').query('sector=="Arctic"').set_index('age')
    a=pd.read_csv(E/'gateway_paths.csv').query('sector=="Arctic" and route=="threshold"')
    data=[]
    for i in AGES:
        f=a[a.age==i]
        q=z.loc[i]
        h=dem(i)
        # The pole ring can contain noninteger means. The open-water algorithm only uses 45° to 83° N.
        assert np.array_equal(h[135:174].round(),h[135:174])
        flat=np.c_[f.lon+180,f.lat+90]
        assert np.array_equal(h[flat[:,1],flat[:,0]],f.z)
        assert f.z.min()==q.critical
        path=flat[:,0]+360*flat[:,1]
        assert (path[0],path[-1])==(int(q.start),int(q.end))
        u=dict(age=int(i),threshold=int(q.critical),weak=int(q.weakest_count),distance=round(float(q.threshold_km),3),path=path.tolist())
        if i in b.index:
            geom,pts,_=sector(i)
            outline=parts(geom.boundary.intersection(S.box(100.00001,45.00001,259.99999,82.99999)))
            assert bool(b.loc[i].connected)==any(poly.covers(S.points(pts)).all() for poly in S.get_parts(geom))
            u.update(coast=bool(b.loc[i].connected),margin=[float(b.loc[i].lo),float(b.loc[i].hi)],outlines=outline)
        data.append(u)
    print(save_js(WEB/'coasts.js','APX_COASTS',dict(slices=data,
        source='Kocsis & Scotese, PaleoCoastlines v7.3, DOI 10.5281/zenodo.7994000, CC BY 4.0. Rejoined, clipped to a sector and rounded to 5 decimal places for display.',
        raw='Scotese & Wright (2018), PALEOMAP PaleoDEM. CC BY 4.0. DOI 10.5281/zenodo.5460860')))
if __name__=='__main__':run()
