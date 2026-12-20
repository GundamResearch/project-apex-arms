"""Scientific cabinet. Source-resolution surfaces and a display mesh for the offline viewer.
No external executable from the archived GaitSym distribution is run.
"""
from io_apex import *
import arm_surface as source
from axial_segments import axial
from transfer_shape import Shift,geom
from steer_arm import BZ,VID
import shutil,zipfile,base64,time,sys
import numpy as np
import fast_simplification as lod
from functools import lru_cache
LIB=Path(os.environ['APEX_LIB'])
WEB=LIB/'Web'
ENGINE=LIB/'Source'
PREVIEW=LIB/'Plates'
CHECK=LIB/'Validation'
for p in (WEB,ENGINE,PREVIEW,CHECK):p.mkdir(exist_ok=True,parents=True)
LABELS=['tail','pelvis','girdle','trunk','neck','skull','mandible','teeth','hindlimb','foot','humerus','forearm','hand','claw']
def raw_cache():
    # Keep a local unmodified data archive for replication. It contains third-party code that
    # is outside the software distribution and outside the public release.
    p=source.source_default()
    q=RAW/p.name
    assert sha(p)==source.SRC_SHA
    if not q.exists():
        if p==q:raise FileNotFoundError(p)
        tmp=q.with_suffix('.stage')
        shutil.copyfile(p,tmp)
        assert sha(tmp)==source.SRC_SHA
        tmp.replace(q)
    assert sha(q)==source.SRC_SHA
    return q
def material(i):
    if i<=81:return 'tail'
    if i==82:return 'pelvis'
    if i in (83,84):return 'girdle'
    if i<110:return 'trunk'
    if i in [111,115]:return 'skull'
    if i in [112,114]:return 'teeth'
    if i==113:return 'mandible'
    return 'neck'
def reduce_mesh(v,f,part):
    n=len(f)
    # The contact surfaces are never decimated. Relative weights favor the high-curvature
    # regions most visible at page scale. Vertebral topology is preserved at full resolution
    # only in the source project.
    ratio=dict(tail=.047,pelvis=.12,girdle=.49,trunk=.062,neck=.077,skull=.18,mandible=.47,teeth=.93,hindlimb=.34,foot=.13)
    want=int(max(min(340,n),round(n*ratio.get(part,1.))))
    if want==n:return v,f
    x,y=lod.simplify(v.copy(),f.copy(),target_count=want,agg=6.25)
    assert len(y)>0
    return x,y
def chunks():
    v,f,index,names=axial()
    offsets=np.r_[0,np.cumsum(np.bincount(index))]
    for j,k in enumerate(names):
        ids=f[offsets[j]:offsets[j+1]]
        a,b=ids.min(),ids.max()
        yield f'AX{j:03d} | {k}',material(j),-1,v[a:b+1].copy(),ids-a,None
    with zipfile.ZipFile(source.source_default()) as z:
        for entry in sorted(z.namelist()):
            if not entry.endswith('.obj'):continue
            label=Path(entry).stem
            if any(q in label for q in ['Axial','Hand','Arm','Forearm']):continue
            x,y,c,u=source.extract_obj(z.read(entry))
            yield label,'foot' if ('Pes' in label or 'Tarsus' in label) else 'hindlimb',-1,x,y,None
    for j,(v,f,c,names) in enumerate(source.bones()):
        for k,name in enumerate(names):
            ff=f[c[f[:,0]]==k];ids=np.flatnonzero(c==k)
            remap=np.full(len(c),-1,'i4');remap[ids]=np.arange(len(ids))
            assert remap[ff].min()>=0
            part='claw' if 'claw' in name else ['humerus','forearm','hand'][j]
            yield name,part,j,v[ids],remap[ff],ids
def validate(v,f):
    assert np.isfinite(v).all() and 0<=f.min()<=f.max()<len(v) and f.shape[1]==3
    p,q,r=v[f[:,0]],v[f[:,1]],v[f[:,2]]
    n=np.cross(q-p,r-p)
    return dict(vertices=len(v),faces=len(f),minimum=v.min(0).tolist(),maximum=v.max(0).tolist(),
        signed_volume=float((p*n).sum()/6.),area=float(np.linalg.norm(n,axis=1).sum()*.5),
        degenerate=int((np.linalg.norm(n,axis=1)<1.e-13).sum()))
def create():
    start=time.perf_counter()
    raw_cache()
    manifest=[];fine={};tape=bytearray();vertex=None;grams=[]
    for k,(name,part,arm,v,f,ids) in enumerate(chunks()):
        code=f's{k:03d}'
        fine[code+'v']=v.astype('<f8')
        fine[code+'f']=f.astype('<i4')
        if ids is not None:fine[code+'idx']=ids
        base=validate(v,f)
        x,y=reduce_mesh(v,f,part)
        lodstatus=validate(x,y)
        assert base['signed_volume']>0 and lodstatus['signed_volume']>0
        if arm>=0:
            np.testing.assert_array_equal(x,v)
            np.testing.assert_array_equal(y,f)
            if arm==2 and VID in ids:vertex=[k,int(np.where(ids==VID)[0][0])]
        xb=x.astype('<f4')
        assert abs(xb-x).max()<1.e-6
        a=len(tape)
        tape.extend(xb.tobytes())
        typ=2 if len(x)<65536 else 4
        tape.extend(y.astype('<u2' if typ==2 else '<u4').tobytes())
        tape.extend(b'\0'*(-len(tape)%4))
        row=dict(code=code,name=name,group=part,arm=arm,offset=a,bytes=typ,source=base,web=lodstatus)
        manifest.append(row)
        if k%30==0:print(k,name,len(y),round(time.perf_counter()-start,2),flush=True)
    assert vertex is not None
    O,p,q,d,u,v,w,J=geom()
    geom_meta=dict(shoulder=O.tolist(),upper=p.tolist(),lower=q.tolist(),hand=d.tolist(),u=u.tolist(),v=v.tolist(),w=w.tolist(),
                  spacer=Shift().delta.tolist(),contact=vertex,contact_source=VID)
    header=dict(version=1,credit=source.CREDIT,doi=source.DOI,units='m',coordinates='x anterior, y left, z up, reference hip origin',
        archive=source.SRC_SHA,mode='pre-spacer right arm. Instantiate with forward() and reflect across y=0 with face winding reversed.',
        groups=LABELS,geometry=geom_meta,objects=manifest)
    np.savez_compressed(ENGINE/'cabinet.npz',**fine)
    header['sha256']=sha(ENGINE/'cabinet.npz')
    put(ENGINE/'cabinet.json',header)
    # Order and indexing are shared across all motion recordings.
    data=dict(source=source.DOI,attribution=source.CREDIT,units='m',geometry=geom_meta,
           items=[dict(name=r['name'],group=r['group'],arm=r['arm'],offset=r['offset'],bytes=r['bytes'],
              nv=r['web']['vertices'],nf=r['web']['faces']) for r in manifest])
    load_script('APX_SKELETON',data|dict(buffer=base64.b64encode(tape).decode('ascii')),WEB/'specimen.js')
    stats=dict(chunks=len(manifest),version=lod.__version__,bytes=len(tape),_sha=header['sha256'],
        seconds=time.perf_counter()-start,contact=vertex)
    for res in ('source','web'):
        def count(q):return int(sum(r[res][q]*(1+(r['arm']>=0)) for r in manifest))
        stats[res]=dict(faces=count('faces'),vertices=count('vertices'),degenerate=count('degenerate'),
             max_deviation=float(max(abs(np.r_[np.subtract(r[res]['minimum'],r['source']['minimum']),
                           np.subtract(r[res]['maximum'],r['source']['maximum'])]).max() for r in manifest)))
    put(CHECK/'assets.json',stats)
    print(stats,flush=True)
def load_script(name,data,f):
    text='window.'+name+'='+json.dumps(data,separators=(',',':'),allow_nan=False,ensure_ascii=False)+';\n'
    f.write_text(text,encoding='utf-8')
if __name__=='__main__':create()
