"""Additional BHI 3033 head and neck observations measured in the reference file frame."""
from arm_input import *
from functools import lru_cache
import numpy as np
import io
from scipy.spatial import cKDTree,ConvexHull
from pathlib import Path
@lru_cache(maxsize=1)
def read(source):
    assert sha(source)=='89dd85e668cbf012e0aca76e344cae4b03e5be6e3bbdcb75ea79b1b904ab54b1'
    hip=np.asarray(REF['hip_origin'])
    coords={}
    with ZipFile(source) as z:
        q=next(s for s in z.namelist() if s.endswith('/AxialSkeleton.obj'))
        b=z.read(q)
        parts=list(re.finditer(rb'^o +([^ \r\n]+)',b,re.M))
        for j,p in enumerate(parts):
            name=p.group(1).split(b'_Untitled')[0].decode()
            if not name.startswith(('atlas','stan_cervical','Upper_','lower_','stan_skull','stan_mandible','palette','dorsal_')):continue
            seq=b[p.end():parts[j+1].start() if j+1<len(parts) else len(b)]
            values=b' '.join(re.findall(rb'^v +(.+)$',seq,re.M))
            xyz=np.fromstring(values,dtype='d',sep=' ').reshape(-1,3)-hip
            assert len(xyz)>0 and name not in coords
            coords[name]=xyz
    return coords
def display(cache):
    for k,a in cache.items():
        print(k,len(a),np.round(a.min(0),3),np.round(a.mean(0),3),np.round(a.max(0),3))
def extract(source,output):
    from traits_io import register
    a=read(source);sh=seg('Right','Shoulder')
    centre=lambda points: np.mean(points,0)
    neck=sorted([k for k in a if k.startswith('stan_cervical')],key=lambda k:centre(a[k])[0])
    assert len(neck)==10
    labels=['dorsal_0']+neck+['atlas_axis']
    b=centre(a['dorsal_0'])
    m=(centre(a[neck[4]])+centre(a[neck[5]]))/2.
    v=centre(a['atlas_axis'])
    targets=a['Upper_teeth']
    recipe=[]
    for n in (3,7,15,31):
        # Probe actual ventral apices nearest to the median coordinate in each of n longitudinal strata.
        picks=[]
        for subset in np.array_split(np.argsort(targets[:,0]),n):
            j=int(subset[np.argmin(targets[subset,2])])
            picks.append(j)
        recipe.append(dict(n=n,indices=picks))
    obj=dict(credit='Modified from Sellers et al. 2017, doi:10.6084/m9.figshare.4700275.v1. CC BY 4.0.',
        description='Coordinates in metres relative to the hip, anterior x, upward z. Project to sagittal plane for BP. Proxies only.',
        filesha=sha(source),base=b.tolist(),middle=m.tolist(),end=v.tolist(),shoulder=sh.tolist(),chain=labels,
        landmarks={k:dict(vertices=len(a[k]),mean=centre(a[k]).tolist(),min=a[k].min(0).tolist(),max=a[k].max(0).tolist()) for k in a},
        dental_xz=np.round(targets[:,[0,2]],7).tolist(),subsets=recipe)
    put(output,obj)
    for n in [b,m,v]:print(n)
    print(targets[recipe[0]['indices']])
    if Path(output).resolve()==(T/'jaw_facts.json').resolve():
        register(T/'jaw_facts.json','jaw_facts.json','Sellers et al. 2017','10.6084/m9.figshare.4700275.v1',
            'src/jaw_facts.py from full archive, file 7674388','Projected upper teeth and neck landmarks on reconstructed BHI 3033 model')
if __name__=='__main__':
    extract(sys.argv[1],T/'jaw_facts.json')
