"""BM4. Coastline positions in the western Arctic sector of PaleoCoastlines v7.3.
Geometry only. The categorical resolution is not improved by denser sampling.
"""
from palaeo import *
from coast_input import BASE
import struct,shapely as S
from shapely.affinity import translate
from scipy.ndimage import label
from itertools import product
from functools import reduce
SCALES=(1.,.5,.25,.125,.0625)
def polygons_only(p):
    if p.is_empty:return []
    if p.geom_type=='Polygon':return [p]
    if hasattr(p,'geoms'):return [v for t in p.geoms for v in polygons_only(t)]
    return []
def file_shape(filename):
    """Uncompressed ESRI shape records 5, 2-D polygons without measures.
    Use parity per feature, union between features. No DBF field required."""
    a=Path(filename).read_bytes()
    assert struct.unpack_from('>i',a,0)==(9994,) and struct.unpack_from('>i',a,24)[0]*2==len(a)
    assert struct.unpack_from('<ii',a,28)==(1000,5)
    box=struct.unpack_from('<4d',a,36)
    i=100;n=0;parts=0;repairs=0;points=0
    ready=[]
    while i<len(a):
        record,size=struct.unpack_from('>ii',a,i);i+=8
        n+=1
        assert record==n
        typ,l,b,r,t,num,m=struct.unpack_from('<i4dii',a,i)
        assert typ==5 and size*2==44+4*num+16*m
        bounds=np.r_[np.frombuffer(a,dtype='<i4',offset=i+44,count=num),m]
        pts=np.frombuffer(a,dtype='<f8',offset=i+44+4*num,count=m*2).reshape(-1,2)
        np.testing.assert_allclose(np.r_[pts.min(0),pts.max(0)],[l,b,r,t],atol=1.e-7)
        assert bounds[0]==0 and min(np.diff(bounds))>=4
        raw=[]
        for u,v in zip(bounds,bounds[1:]):
            p=pts[u:v]
            np.testing.assert_allclose(p[0],p[-1],atol=1.e-7)
            curve=S.Polygon(p)
            if not curve.is_valid:
                repairs+=1
                curve=S.union_all(polygons_only(S.make_valid(curve)))
            raw.append(curve)
            parts+=1
        ready.extend(polygons_only(reduce(S.symmetric_difference,raw)))
        points+=m;i+=size*2
    shape=S.union_all(ready)
    assert shape.is_valid
    np.testing.assert_allclose(shape.bounds,box,atol=1.e-7)
    return shape,dict(polygons=n,parts=parts,points=points,repaired=repairs)
def sector(age):
    x=pd.read_csv(BASE/'sources.csv').set_index('age').loc[age]
    assert sha(ROOT/x.file)==x.sha256
    p,m=file_shape(ROOT/x.file)
    q=p.intersection(S.box(100,45,180,83))
    r=translate(p.intersection(S.box(-180,45,-100,83)),xoff=360.)
    joined=S.set_precision(q.union(r),grid_size=1.e-8)
    centre=positions(age)[5:7]
    centre[:,0]=centre[:,0]%360.
    return joined,centre,m
def aeqd(coords,centre):
    """Projection x positive east relative to the chosen meridian, y positive north."""
    lon,lat=centre
    q=sphere(coords[:,0],coords[:,1])
    east=sphere(lon+90.,0)
    north=sphere(lon,lat+90.)
    pt=sphere(lon,lat)
    x=q@east;y=q@north
    norm=np.hypot(x,y)
    d=np.arctan2(norm,q@pt)
    k=EARTH*d/np.maximum(1.e-13,norm)
    return np.stack([k*x,k*y],-1)
def matches(obj,points):return any(all(g.covers(q) for q in points) for g in polygons_only(obj))
def margin(shape,xy,origin):
    # Densify before projection to preserve the clipped boundary.
    p=S.transform(S.segmentize(shape,.15),lambda x:aeqd(x,origin))
    if not p.is_valid:p=S.union_all(polygons_only(S.make_valid(p)))
    points=list(S.points(aeqd(xy,origin)))
    trial=lambda x:matches(p.buffer(x,quad_segs=16),points) if x else matches(p,points)
    # q is the signed horizontal erosion margin. Positive when connected.
    a,b=-2000.,2000.
    assert not trial(a) and trial(b)
    for _ in range(16):
        z=(a+b)*.5
        if trial(z):b=z
        else:a=z
    return -b,-a,int(trial(0.))
def raster(shape,xy,res,offset):
    x=np.arange(100,260+1.e-6,res)+res*offset[0]
    y=np.arange(45,83+1.e-6,res)+res*offset[1]
    x=x[x<=260];y=y[y<=83]
    q=S.contains_xy(shape,x[None,:],y[:,None])
    a,_=label(q)
    i=np.argmin(abs(x[:,None]-xy[None,:,0]),0)
    j=np.argmin(abs(y[:,None]-xy[None,:,1]),0)
    u,v=a[j,i]
    return dict(scale=res,lon_offset=offset[0],lat_offset=offset[1],cells=q.size,land=int(q.sum()),
                live=int(u>0 and v>0),connected=int(u>0 and v==u))
def run():
    rows=[];cells=[]
    for t in sorted(pd.read_csv(BASE/'sources.csv').age):
        g,xy,m=sector(t)
        pts=S.points(xy)
        valid=g.covers(pts)
        link=matches(g,pts)
        lo,hi,c=margin(g,xy,(180.,69.))
        lo2,hi2,c2=margin(g,xy,(180.,90.))
        assert c==c2==link
        r=dict(age=t,connected=int(link),alaska=int(valid[0]),siberia=int(valid[1]),lo=lo,hi=hi,lo_pole=lo2,hi_pole=hi2,**m)
        rows.append(r);print(t,link,valid,round(lo,2),round(lo2,2),m,flush=True)
        S.prepare(g)
        for res in SCALES:
            for off in product((0.,.5),repeat=2):cells.append(dict(age=t,**raster(g,xy,res,off)))
    for f,values in [('coast_vectors.csv',rows),('coast_grid.csv',cells)]:pd.DataFrame(values).to_csv(E/f,index=False)
if __name__=='__main__':run()
