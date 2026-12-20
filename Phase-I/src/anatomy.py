"""Inspect author OBJ files, reconstruct convex hulls, produce a local level of detail for replay.
No external images, textures or shaders. Scientific input uses un-decimated vertices.
"""
from pathlib import Path
import os,re,xml.etree.ElementTree as ET,csv,json,hashlib
from zipfile import ZipFile
import numpy as np
from scipy.spatial import ConvexHull
import fast_simplification
R=Path(__file__).resolve().parents[1]
D=R/'data/raw'
IN=R/'data/inputs'
out=R/'lab/assets'
out.mkdir(parents=True,exist_ok=True)
W=Path(os.environ['APEX_TEMP'])
def obj(text,withfaces=True):
    # OBJ positions all in metres; faces use file-global indices.
    vv=re.findall(rb'^v ([^\n]+)',text,re.M)
    v=np.fromstring(b' '.join(vv).decode('ascii'),sep=' ').reshape(-1,3)
    if not withfaces:return v,None
    ff=re.findall(rb'^f ([^\n]+)',text,re.M)
    assert b' '.join(ff).count(b' ')==3*len(ff)-1
    fs=b' '.join(ff)
    if b'/' in fs:
        fs=re.sub(rb'/[0-9]*/[0-9]+',b'',fs)
    f=np.fromstring(fs.decode('ascii'),dtype=np.int32,sep=' ').reshape(-1,3)-1
    return v,f
def process():
    idx=ET.parse(D/'peerj-05-3420-s004.xml')
    z=ZipFile(D/'GaitSym_Software_and_Files.zip')
    byfile={b.get('GraphicFile'):b for b in idx.findall('BODY')}
    files={n.split('/')[-1]:n for n in z.namelist() if 'GaitSym Bones/' in n and n.endswith('.obj')}
    full={}; records=[]; lod={}; coll=[]; allv={}
    for fn,b in byfile.items():
        n=b.get('ID')
        raw=z.read(files[fn])
        split=re.split(rb'^o ([^\n]*)\n',raw,flags=re.M)
        parts=list(zip(split[1::2],split[2::2])) if len(split)>1 else [(fn.encode(),raw)]
        vset=[];fset=[];org=0;low=0
        for name,block in parts:
            v,f=obj(block)
            if not len(v): continue
            f-=org
            assert f.min()>=0 and f.max()<len(v)
            tag=name.decode().strip()
            coll.append(dict(body=n,part=tag,n_v=len(v),n_f=len(f),**{a+x:float(z) for a,vs in [('min_',v.min(0)),('max_',v.max(0)),('mean_',v.mean(0))] for x,z in zip('xyz',vs)}))
            if len(parts)>1:
                target=min(len(f),max(130,int(len(f)*0.071)))
            else:
                target=min(len(f),max(680,int(len(f)*.23)))
            if target<len(f):
                a,t=fast_simplification.simplify(v,f,target_count=target,agg=6.0)
            else:a,t=v,f
            assert a.shape[0]>0 and np.isfinite(a).all()
            vset.append(a)
            fset.append(t+low)
            allv[n+str(org)]=v
            org+=len(v)
            low+=len(a)
        vert=np.vstack([vs for k,vs in allv.items() if k.startswith(n)])
        full[n]=vert
        a=np.vstack(vset);t=np.vstack(fset)
        assert t.min()>=0 and t.max()<len(a)
        off=np.fromstring(b.get('Offset'),sep=' ')
        lod[n+'_v']=(a+off).astype('f4')
        lod[n+'_f']=t.astype('i4')
        records.append(dict(id=n,file=fn,vertex_count=len(vert),lod_faces=len(t),hull_m3=ConvexHull(vert).volume,mass_kg=float(b.get('Mass')),offset=off.tolist(),bounds_m=[vert.min(0).tolist(),vert.max(0).tolist()]))
        print(n,len(vert),len(t),np.round([vert.min(0),vert.max(0)],4).tolist(),flush=True)
    with (IN/'bone_parts.csv').open('w',newline='',encoding='utf8') as fp:
        w=csv.DictWriter(fp,list(coll[0].keys()));w.writeheader();w.writerows(coll)
    np.savez_compressed(W/'bone_cloud.npz',**full)
    np.savez_compressed(W/'bone_lod.npz',**lod)
    # XML stress joints split three bones per leg. Different groupings give different body hulls.
    summed=sum(r['hull_m3'] for r in records)
    merged={n:v for n,v in full.items() if not n.endswith(('Prox','Dist'))}
    for n in ('Thigh','Shank','Tarsus'):
        for side in ('Left','Right'):
            k=side+n;merged[k]=np.vstack([full[k+'Prox'],full[k+'Dist']])
    mhull={n:ConvexHull(v).volume for n,v in merged.items()}
    summary=dict(parts=records,hull_21_sum=summed,hull_15=mhull,hull_15_sum=sum(mhull.values()),notes='AxialSkeleton is a single linked body. An undivided hull enclosing all its bones is NOT the original multi-segment calibration.')
    (IN/'skeleton.json').write_text(json.dumps(summary,indent=2),'utf8')
    print('hulls',summed,sum(mhull.values()))
if __name__=='__main__':process()
