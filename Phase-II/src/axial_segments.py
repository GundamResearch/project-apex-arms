"""Decode only the CC BY 4.0 geometry arrays in the source archive.
Temporary collision cache only. Reusable derivative meshes belong in the model library.
"""
import os,zipfile,re
from pathlib import Path
import arm_surface as arm
import numpy as np
from io_apex import OUT,ROOT,sha,put,get
from functools import lru_cache
STORE=Path(os.environ.get('APEX_WORK',str(OUT/'build')))/'axial'
def split_arrays(source):
    v,f,c,groups=[],[],[],[]
    parts=list(re.finditer(rb'^o +([^ \r\n]+)',source,re.M))
    start=0
    for j,p in enumerate(parts):
        name=p.group(1).split(b'_Untitled')[0].decode()
        seq=source[p.end():parts[j+1].start() if j+1<len(parts) else len(source)]
        values=b' '.join(re.findall(rb'^v +(.+)$',seq,re.M))
        verts=np.fromstring(values,dtype='f8',sep=' ').reshape(-1,3)-arm.body.REF['hip_origin']
        faces=b' '.join(re.findall(rb'^f +(.+)$',seq,re.M))
        faces=np.fromstring(re.sub(rb'/[^ \r\n\t]*',b'',faces),dtype='i4',sep=' ').reshape(-1,3)-1
        assert faces.min()>=start and faces.max()<start+len(verts),(name,faces.min(),faces.max(),start,len(verts))
        groups.append(name);v.append(verts);f.append(faces);c.append(np.full(len(faces),j,'i4'))
        start+=len(verts)
    return np.concatenate(v),np.concatenate(f),np.concatenate(c),np.array(groups)
@lru_cache
def axial():
    key=STORE/'meta.json'
    files=[STORE/(x+'.npy') for x in ('v','f','id','label')]
    if not key.is_file():
        STORE.mkdir(exist_ok=True,parents=True)
        source=arm.source_default()
        assert sha(source)==arm.SRC_SHA
        with zipfile.ZipFile(source) as z:
            body=z.read(next(p for p in z.namelist() if p.endswith('/AxialSkeleton.obj')))
            groups=split_arrays(body)
        for p,q in zip(files,groups):np.save(p,q,allow_pickle=False)
        put(key,dict(derived_from=arm.SRC_SHA,credit=arm.CREDIT,sha=[sha(p) for p in files]))
    assert get(key)['sha']==[sha(p) for p in files]
    return tuple(np.load(p,'r') for p in files)
if __name__=='__main__':
    v,f,c,parts=axial()
    print(v.shape,f.shape,c.shape,parts.shape,len(set(parts)),v.min(0),v.max(0),flush=True)
    print(parts[-41:])