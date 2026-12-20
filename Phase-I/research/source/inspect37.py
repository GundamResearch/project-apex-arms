import bpy,numpy as np,json,os,sys,hashlib,struct,math
from pathlib import Path
root=Path(sys.argv[sys.argv.index('--')+1]);stats=json.loads((root/'checks/meshes.json').read_text())
p=root/'glb/APEX_Forces.glb'
data=p.read_bytes()
size=int.from_bytes(data[12:16],'little')
info=json.loads(data[20:20+size])
assert len(info['meshes'])==4 and not info.get('images',[])
def attr(i):
    a=info['accessors'][i];v=info['bufferViews'][a['bufferView']]
    assert a['componentType']==5126 and a['type']=='VEC3'
    return np.frombuffer(data,offset=28+size+v.get('byteOffset',0)+a.get('byteOffset',0),count=a['count']*3,dtype='<f4').reshape(-1,3)
for m in info['meshes']:
    for item in m['primitives']:
        v=attr(item['attributes']['COLOR_0'])
        if item['material']==0:assert len(v)==10752 and np.ptp(v[:,0])>.5 and v.min()>=0 and v.max()<=1
        else:assert abs(v-1.).max()==0.
def verify(blend):
    s=bpy.context.scene
    assert s.unit_settings.scale_length==1 and s.unit_settings.system=='METRIC'
    out=[]
    for q in stats:
        ob=bpy.data.objects[q['id']]
        co=np.array([ob.matrix_world@v.co for v in ob.data.vertices])
        tri=sum(len(p.vertices)-2 for p in ob.data.polygons)
        assert len(ob.data.materials)==2 and tri==q['quads']*2
        delta=max(np.abs(co.min(axis=0)-np.array(q['min_xyz'])-q['translation_m']).max(),np.abs(co.max(axis=0)-np.array(q['max_xyz'])-q['translation_m']).max())
        assert delta<1e-6 and np.isfinite(co).all()
        if blend:
            assert len(ob.data.attributes['vm_MPa'].data)==len(co)
            assert len(ob.data.color_attributes)==1 and len(co)==q['vertices']
        out.append(dict(name=ob.name,vertices=len(co),triangles=tri,bbox_error_m=float(delta)))
    return out
before=verify(True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(p),merge_vertices=False,import_shading='NORMALS')
after=verify(False)
(root/'checks/roundtrip.json').write_text(json.dumps(dict(native=before,glb=after,colors='tested both primitives',blender=bpy.app.version_string,sha=hashlib.sha256(data).hexdigest()),indent=2),'utf8')
print('Reimport OK',len(after),max(q['bbox_error_m'] for q in after))
