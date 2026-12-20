"""Run in Blender 5.x. Editable solid samples, stress cap colors and native lighting."""
from pathlib import Path
import bpy,bmesh,numpy as np,math,json,os,hashlib,sys
from mathutils import Vector
root=Path(os.environ.get('APEX_SOLID_MODEL',str(Path(__file__).resolve().parents[1])))
if '--' in sys.argv:root=Path(sys.argv[sys.argv.index('--')+1])
D=np.load(root/'source/fields.npz')
rec=json.loads((root/'source/evidence.json').read_text('utf8'))
assert hashlib.sha256((root/'source/fields.npz').read_bytes()).hexdigest()==rec['sha']
bpy.ops.wm.read_factory_settings(use_empty=True)
s=bpy.context.scene
s.name='Same force  |  1.56560 s'
s.unit_settings.system='METRIC';s.unit_settings.length_unit='MILLIMETERS';s.unit_settings.scale_length=1.
s.render.engine='CYCLES';s.cycles.samples=12;s.cycles.use_denoising=True
s.render.threads_mode='FIXED';s.render.threads=10;s.cycles.device='CPU'
s.render.film_transparent=True;s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGBA'
s.view_settings.view_transform='Standard';s.view_settings.look='None';s.view_settings.exposure=-.56
s.world=bpy.data.worlds.new('Studio');s.world.use_nodes=True
s.world.node_tree.nodes.get('Background').inputs['Color'].default_value=(.78,.87,1.,1)
s.world.node_tree.nodes.get('Background').inputs['Strength'].default_value=.42
def color(hexstr):
    rgb=np.array([int(hexstr[j:j+2],16)/255. for j in (0,2,4)])
    return np.where(rgb>.04045,((rgb+.055)/1.055)**2.4,rgb/12.92)
def newmat(label,hexstr):
    mat=bpy.data.materials.new(label);mat.diffuse_color=(*color(hexstr),1.);mat.use_nodes=True
    t=mat.node_tree;bs=t.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=mat.diffuse_color
    bs.inputs['Roughness'].default_value=.65
    bs.inputs['Specular IOR Level'].default_value=.24
    return mat,bs,t
skin=newmat('Neutral cut  /  no axial stress map','b29b7a')[0]
cap,bs,nodes=newmat('Center slice  /  von Mises 0 to 120 MPa','ffffff')
attr=nodes.nodes.new('ShaderNodeVertexColor');attr.layer_name='Mises';attr.location=(-540,80)
nodes.links.new(attr.outputs['Color'],bs.inputs['Base Color'])
bs.inputs['Specular IOR Level'].default_value=.018;bs.inputs['Roughness'].default_value=.92
ticks=np.array([color(h) for h in ('173b60','1e677d','178c91','82c6b0','f2e8c2','f19063','c63e2b','73152b')])
def ramp(values):
    rgb=np.ones((len(values),4),dtype='f4')
    for i in range(3):rgb[:,i]=np.interp(values,np.linspace(0,120,len(ticks)),ticks[:,i])
    return rgb
items={};reports=[]
def build(q):
    name=q['id'];b,variant=name.split('_')
    xy=D[b+'_xy']*.001;vals=D[name];R,K=vals.shape
    N=R*K
    # Shared top face nodes and their uncolored duplicates on the reverse.
    pos=np.zeros((2*N,3));pos[:N,:2]=pos[N:,:2]=xy.reshape(-1,2);pos[N:,2]=-rec['display_depth_mm']*.001
    faces=[]
    for j in range(R-1):
        for k in range(K):
            i=j*K+k;a=j*K+(k+1)%K
            faces.append([i,i+K,a+K,a])
    count=len(faces)
    faces.extend([[idx+N for idx in reversed(f)]for f in faces[:count]])
    for j in (0,R-1):
        for k in range(K):
            i=j*K+k;a=j*K+(k+1)%K
            f=[i,i+N,a+N,a]
            faces.append(f if j else f[::-1])
    mesh=bpy.data.meshes.new(name+' | d surface');mesh.from_pydata(pos.tolist(),[],faces);mesh.materials.append(cap);mesh.materials.append(skin)
    assert not mesh.validate()
    mesh.update()
    layer=mesh.color_attributes.new(name='Mises',type='FLOAT_COLOR',domain='POINT')
    rgb=np.ones((2*N,4),dtype='f4');rgb[:N]=ramp(vals.ravel())
    layer.data.foreach_set('color',rgb.ravel())
    stress=mesh.attributes.new('vm_MPa',type='FLOAT',domain='POINT')
    stress.data.foreach_set('value',np.r_[vals.ravel(),np.full(N,-1.)].astype('f4'))
    mat=np.ones(len(faces),dtype=np.int32);mat[:count]=0
    mesh.polygons.foreach_set('material_index',mat)
    for p in mesh.polygons:
        if p.index>=2*count:p.use_smooth=True
    obj=bpy.data.objects.new(name,mesh);s.collection.objects.link(obj)
    obj.location=(.235 if b=='X31'else -.235,.287 if variant=='off'else -.287,.142)
    obj['pressure_unit']='MPa';obj['vm_max_MPa']=q['MPa'];obj['history']='S15 series 31 K P01 disk'
    obj['transverse_scale']=int(variant=='on');obj['source_time_s']=rec['time_s']
    obj['side_surface']='neutral. Display slice depth 142 mm'
    bm=bmesh.new();bm.from_mesh(mesh)
    defects=sum(not e.is_manifold or not e.is_contiguous for e in bm.edges)
    vol=bm.calc_volume(signed=True);bm.free()
    assert defects==0 and vol>0
    assert all(p.normal.z>.99 for p in list(mesh.polygons)[:count])
    obj.select_set(True)
    reports.append(dict(id=name,vertices=len(pos),quads=len(faces),mm3=vol*1e9,area_mm2=vol*1e9/142,exceptions=defects,
        min_xyz=pos.min(0).tolist(),max_xyz=pos.max(0).tolist(),translation_m=list(obj.location)))
    return obj
for q in rec['fields']:items[q['id']]=build(q)
bpy.ops.export_scene.gltf(filepath=str(root/'glb/APEX_Forces.glb'),export_format='GLB',use_selection=True,export_extras=True,
        export_animations=False,export_normals=True,export_attributes=False,export_materials='EXPORT',export_cameras=False,export_lights=False)
def point(o,at):o.rotation_euler=(Vector(at)-o.location).to_track_quat('-Z','Y').to_euler()
for name,x,y,z,power,size,tint in [('Key',-1.2,-1.5,2.7,86,1.9,(1.,.93,.82)),('Rim',1.3,1.4,1.8,43,1.18,(.8,.89,1.)),('Fill',1.2,-1.15,.7,27,1.27,(.87,.93,1.))]:
    d=bpy.data.lights.new(name,'AREA');d.energy=power;d.shape='DISK';d.size=size;d.color=tint
    e=bpy.data.objects.new(name,d);e.location=(x,y,z);s.collection.objects.link(e);point(e,(0,0,.075))
c=bpy.data.cameras.new('Plate');cam=bpy.data.objects.new('Plate',c);s.collection.objects.link(cam);s.camera=cam
c.type='ORTHO';c.ortho_scale=1.105;cam.location=(0,-1.22,2.9)
point(cam,(0,0,.081))
s.render.resolution_x=1730;s.render.resolution_y=1870;s.render.resolution_percentage=100
s.render.filepath='//preview/Plate.png'
bpy.ops.object.select_all(action='DESELECT');bpy.context.view_layer.objects.active=items['F27_on']
for a in bpy.context.screen.areas:
    if a.type=='VIEW_3D':
        space=a.spaces.active;space.region_3d.view_perspective='CAMERA'
        space.shading.type='SOLID';space.shading.color_type='VERTEX'
        space.overlay.show_overlays=False
s['Legend']='Top row: V removed. Lower: V restored. Left: F27. Right: X31. Same action at 1.56560 s.'
s['Display']='Displayed top faces carry node-averaged equivalent stress in MPa. Outer and inner sidewalls are neutral geometry.'
t=bpy.data.texts.new('READ ME')
t.write((root/'README.md').read_text('utf8'))
bpy.context.preferences.filepaths.save_version=0
(root/'checks/meshes.json').write_text(json.dumps(reports,indent=2),'utf8')
bpy.ops.wm.save_as_mainfile(filepath=str(root/'APEX_Forces.blend'),compress=True)
if os.environ.get('APEX_NORENDER')!='1':
    s.render.filepath=str(root/'preview/Plate.png');bpy.ops.render.render(write_still=True)
    for name,m in items.items():
        for q in items.values():q.hide_render=q!=m
        c.ortho_scale=.441
        focus=m.location+Vector((0.,0.,-.060))
        cam.location=focus+Vector((-.48,-1.45,2.90));point(cam,focus)
        s.render.resolution_x=1080;s.render.resolution_y=1080
        s.render.filepath=str(root/('preview/'+name+'.png'))
        bpy.ops.render.render(write_still=True)
