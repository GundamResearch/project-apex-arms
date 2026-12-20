"""Read the archived CC BY reconstruction. Extract only geometry, no executables.
The reference hip frame is the one in the original body moments extraction.
"""
from io_apex import *
import re,zipfile,numpy as np,sys
import mechanics as body
from scipy.spatial import ConvexHull
from traits_io import register,T
from functools import lru_cache
CREDIT='Sellers et al., 2017. PeerJ 5:e3420. CC BY 4.0. Derived vertices, frame and supporting extrema, with modifications.'
DOI='10.6084/m9.figshare.4700275.v1'
SRC_SHA='89dd85e668cbf012e0aca76e344cae4b03e5be6e3bbdcb75ea79b1b904ab54b1'
FILES=['RightArm','RightForearm','RightHand']
def extract_obj(f):
    current='';n=0;V=[];F=[];klass=[];group=[]
    for row in f.splitlines():
        if row.startswith(b'o '):
            current=row[2:].split(b'_Untitled')[0].decode()
            group.append(current);n=len(group)-1
        if row.startswith(b'v '):
            V.append(row[2:]);klass.append(n)
        if row.startswith(b'f '):
            a=[int(i.split(b'/')[0]) for i in row[2:].split()]
            assert len(a)==3
            F.append(a)
    v=np.fromstring(b' '.join(V),sep=' ').reshape(-1,3)-body.REF['hip_origin']
    f=np.array(F,dtype='i4')-1
    cls=np.array(klass,'i4')
    assert f.min()>=0 and f.max()<len(v) and np.all(cls[f]==cls[f[:,0],None])
    return v,f,cls,group
def source_default():
    if os.getenv('APEX_ARCHIVE'):return Path(os.environ['APEX_ARCHIVE'])
    if os.getenv('APEX_OLD'):return Path(os.environ['APEX_OLD'])/'data/raw/GaitSym_Software_and_Files.zip'
    return RAW/'GaitSym_Software_and_Files.zip'
@lru_cache
def bones():
    p=source_default()
    assert sha(p)==SRC_SHA
    with zipfile.ZipFile(p) as f:
        return [extract_obj(f.read(next(x for x in f.namelist() if x.endswith('/'+n+'.obj')))) for n in FILES]
def compact():
    out={};meta=dict(doi=DOI,credit=CREDIT,sha=SRC_SHA,pieces=[],units='m',origin='Reference hip, right arm y<0')
    for i,(v,f,c,q) in enumerate(bones()):
        prefix=FILES[i];ids=ConvexHull(v).vertices
        with np.errstate(invalid='raise'):
            proper=(v[f[:,1]]-v[f[:,0]]);sec=(v[f[:,2]]-v[f[:,0]])
            area=np.linalg.norm(np.cross(proper,sec),axis=1)*.5
        out[prefix]=v[ids]
        name=np.array(q)
        claw=np.array([2 if '2_claw' in x else 1 if '1_claw' in x else 0 for x in name])
        out[prefix+'_claw']=claw[c[ids]].astype('i4')
        out[prefix+'_id']=ids.astype('i4')
        rec=dict(name=prefix,vertices=len(v),faces=len(f),hull=len(ids),labels=q,area=float(area.sum()),degenerate=int((area<1.e-17).sum()))
        meta['pieces'].append(rec);print(rec,flush=True)
    # Numerical supporting vertices, in fixed skeletal coordinates, independent of pose.
    p=T/'limb_support.npz'
    if not p.is_file():
        np.savez_compressed(p,**out)
    with np.load(p) as z:
        for k,v in out.items():np.testing.assert_array_equal(z[k],v)
    a=T/'limb_input.json';put(a,meta)
    for f in (p,a):register(f,f.name,CREDIT,DOI,'derived by src/arm_surface.py','Bony support points for contact and intrusion checks')
if __name__=='__main__':compact()
