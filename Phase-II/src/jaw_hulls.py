"""BP4. Jaw outlines, lower tooth markers and starting hinge in a reconstructed pose."""
import bite_space as bs
from jaw_facts import read
from traits_io import *
import numpy as np,sys
from scipy.spatial import ConvexHull,cKDTree
def extract(src):
    x=read(src)
    v=np.array(bs.DATA['end']);v[1]=x['stan_skull'][:,1].mean()
    c=x['stan_skull']-v
    l=x['stan_mandible']-v
    a=x['palette']-v
    k=x['Upper_teeth']-v
    b=x['lower_teeth']-v
    d,j=cKDTree(c).query(l)
    pins=[]
    for r in [.005,.010,.015,.020,.025]:
        near=l[(d<r)&(abs(l[:,1])>.20)&(l[:,0]<.3)]
        pins.append(dict(distance=r,vertices=len(near),pin=np.median(near,0)[[0,2]].round(8).tolist()))
    def envelope(v):
        a=v[:,[0,2]]
        return a[ConvexHull(a).vertices].round(8).tolist()
    p=np.array(pins[2]['pin'])
    w=b[:,[0,2]]-p
    angle=np.unwrap(np.arctan2(w[:,1],w[:,0]))
    # Positive closer is counterclockwise in the x-z section.
    # Sample tips on lower teeth by height perpendicular to their principal row.
    pc=np.linalg.eigh(np.cov(w.T))[1][:,-1]
    pc=pc*np.sign(pc[0]);normal=pc[::-1]*[-1,1]
    low=[]
    for a0 in (15,31,63):
        j=[int(ix[np.argmax(w[ix]@normal)]) for ix in np.array_split(np.argsort(w@pc),a0)]
        low.append(dict(count=a0,idx=j))
    np.testing.assert_allclose(k[:,[0,2]],bs.TEETH,rtol=0,atol=5.1e-8)
    info=dict(credit=bs.DATA['credit'],frame='Reconstructed assembly in m. Atlas x and z. Mean transverse skull y reset to 0. Projected outlines are outer planar convex hulls.',
      source=sha(src),centre=v.round(9).tolist(),pins=pins,skull=envelope(np.vstack((c,a))),lower=envelope(l),palate=envelope(a),
      upper_xyz=k.round(8).tolist(),lower_xyz=b.round(8).tolist(),lower_choice=low,axis=pc.tolist())
    f=T/'jaw_hulls.json'
    put(f,info)
    register(f,f.name,'Sellers et al. 2017','10.6084/m9.figshare.4700275.v1','src/jaw_hulls.py from original archive, file 7674388',
         'Hinge proxies, projected convex outlines and 3D dental landmarks')
    print(pins,pc,len(info['skull']),len(info['lower']))
    print(b[low[0]['idx']].round(3))
if __name__=='__main__':extract(Path(sys.argv[1]))
