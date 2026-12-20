"""Transfer the fitted rigid transforms, not an illustration fitted by eye.
The time coordinate for the unloaded approach or load ramp carries no implied speed.
The displaced-load records in rock have independent physical time in seconds.
"""
from gallery_mesh import *
from steer_arm import swing,state,turnvector,condition,wh,TO,G0
from transfer_shape import P,Q,R,DIST
import pandas as pd
from scipy.spatial.transform import Rotation
from math import pi
BW=wh.BW
ROCK=['t','pitch','velocity','reaction_x','reaction_y','reaction_z','friction','effort','shoulder','elbow','wrist']
PATH=['angle','load','x','y','z','clearance_y','gap','shoulder','elbow','wrist','effort','support','fx','fy','fz']
def radius(kg):return (kg/(4.*pi*950.*.49/3.))**(1./3.)
def trial_meta():
    q=get(BZ/'scenes.json')
    h=get(BW/'approach'/'scenes.json')['scenes']
    for key,step,gain in [('reference',0.,0.),('longer',0.,50.),('proximal',-50.,0.)]:
        yield dict(id=key,provenance='display',step=step,extra=gain,stop=60.,wrist=0.,axis=turnvector(0.,320.).tolist(),
              tilt=0.,azimuth=320.,kg=60.,squeeze=0.,sign=0)
    for i in (0,1,2,3):
        y=h[i]
        yield dict(id=['exchange','unstable','exchange80','unstable80'][i],provenance='BW5',
           step=y['step'],extra=0.,stop=-y['theta1'],wrist=y['theta3'],axis=turnvector(0.,320.).tolist(),
           tilt=0.,azimuth=320.,kg=y['kg'],squeeze=y['squeeze'],sign=y['sign'],center=[y['x'],0.,y['z']],
           sourcepoint=[y['point_x'],y['point_y'],y['point_z']],mu=y['mu_required'],normal=y['normal'],torque=y['torque'],
           offset=y['offset'],margin=y['axial_clear'],inertia=y['inertia'],ref=i)
    bounds=pd.read_csv(BZ/'bounds.csv')
    for i in [1,3,5,7,0,2,4,6,8]:
        y=q[i];w='neutral' if y['wrist']==0. else 'wall'
        t=bounds.loc[(bounds.stop==60)&(bounds.step==0.)&(bounds.gap==18)&(bounds.extra==0.)&(bounds.wrist==w)&(bounds.kg==y['kg'])]
        assert len(t)==1
        yield dict(id='axis'+str(i),provenance='BZ',sourcepoint=y['point'],extra=0.,mu=y['mu_required'],
           ref=i,margin=y['axial_clearance'],necessary=float(t.low.iloc[0]),
           **{k:y[k] for k in ['step','stop','wrist','axis','tilt','azimuth','kg','squeeze','sign','center','normal','torque','offset','inertia','shoulder_total']})
def read_paths():
    m=pd.read_csv(BW/'approach'/'motion.csv')
    z=pd.read_csv(BZ/'rock.csv.gz')
    reference=pd.read_csv(BW/'approach'/'approach.csv')
    return m,z,reference
def make(basis,traces):
    item=basis.copy()
    b=Shift(step=item['step'],increase=item['extra'])
    arrow=np.asarray(item['axis']);phi=item['wrist'];kg=item['kg']
    assert np.linalg.norm(arrow-turnvector(item['tilt'],item['azimuth']))<1.e-13
    t=np.linspace(0.,1.,121);s=.5-.5*np.cos(np.pi*t)
    angle=s*item['stop']
    force=np.arange(1,121,dtype='f8')/120 if item['sign']!=0 else np.empty(0)
    tr=swing(b,angle,arrow,phi)
    verts=[b.bone(j,p[0]) for j,p in enumerate(source.bones())]
    _,J,U,C=state(b,item['stop'],arrow,phi)
    hand=tr[:,2,:,:3]@verts[2][VID]+tr[:,2,:,3]
    rad=radius(kg)
    vmax=verts[2]
    # Lateral bound uses every vertex and applies to any material point on any hand triangle.
    outward=(tr[:,2,1,:3]@vmax.T+tr[:,2,1,3,None]).max(1)
    D=hand[-1]
    if not item['sign']:
        assert outward.max()<-rad
        item.update(center=[D[0],0.,D[2]],offset=0.)
    else:
        np.testing.assert_allclose(D,item['sourcepoint'],atol=1.e-12,rtol=0.)
    cen=np.asarray(item['center'])
    tr=np.concatenate([tr,np.repeat(tr[-1:],len(force),0)])
    ang=np.r_[angle,np.full_like(force,angle[-1])]
    alpha=np.r_[np.zeros_like(angle),force]
    q=tr[:,2,:,:3]@verts[2][VID]+tr[:,2,:,3]
    gap=np.linalg.norm((q-cen)/[.7,1.,.7],axis=-1)-rad
    lateral=-rad-np.r_[outward,np.full_like(force,outward[-1])]
    base=condition(b)[4:]
    force_xyz=alpha[:,None]*np.array([0.,item['squeeze'],.5*kg*G0])
    pose=Rotation.from_rotvec(np.deg2rad(ang)[:,None]*arrow).as_matrix()
    _,J0,U0,C0=state(b,0.,arrow,phi)
    if item['provenance']!='BZ':U0[0]*=-1.
    O=J0[0]
    def move(x):return O+np.einsum('tij,kj->tki',pose,x-O)
    joint=move(J0);cm=move(C0);axes=np.einsum('tij,kj->tki',pose,U0)
    np.testing.assert_allclose(joint[-1],J,atol=1.e-13,rtol=0.)
    np.testing.assert_allclose(cm[-1],C,atol=1.e-13,rtol=0.)
    M=[]
    for j in range(3):
        arm=np.sum(np.cross(cm[:,j:]-joint[:,j,None],np.array([0.,0.,G0]))*base[None,j:,None],1)
        wrist=np.cross(q-joint[:,j],force_xyz)
        M.append(arm+wrist)
    moment=np.stack(M,1)
    tau=np.sum(axes*moment,-1)
    effort=np.max(np.abs(tau)/TO,axis=-1)
    assert effort.max()<1.
    support=kg*G0*(1.-alpha)
    np.testing.assert_allclose(2*force_xyz[:,2]+support,kg*G0,atol=1.e-12)
    if item['sign']:
        assert abs(gap[-1])<1.e-10 and gap[:120].min()>0.
        np.testing.assert_allclose(tau[-1],item['torque'],rtol=0.,atol=1.e-10)
        if 'shoulder_total' in item:assert abs(item['shoulder_total']-np.linalg.norm(moment[-1,0]))<1.e-10
    route=np.c_[ang,alpha,q,lateral,gap,tau,effort,support,force_xyz]
    assert route.shape[1]==len(PATH)
    m,z,raw=traces;rock=None
    if item['provenance']=='BZ':rock=z.loc[(z.case==item['ref'])&(z.side==1)]
    if item['provenance']=='BW5':
        f=(raw.step==item['step'])&(raw.sign==item['sign'])
        rock=m.loc[(m.step==item['step'])&(m.sign==item['sign'])&(m.side==1)]
        np.testing.assert_allclose(route[:,[2,3,4,6,7,8,9,11]],raw.loc[f,['x','y','z','point_radial_gap','shoulder','elbow','wrist','stand']],rtol=0.,atol=1.e-10)
    if rock is not None:
        assert len(rock)==1001
        pitch=np.deg2rad(rock.pitch.to_numpy())
        check=kg*.5*(G0+item['offset']*(-np.sin(pitch)**2*kg*G0*item['offset']/item['inertia']-np.cos(pitch)*rock.velocity.to_numpy()**2))
        np.testing.assert_allclose(check,rock.reaction_z.values,atol=1.e-10,rtol=0.)
        item['rock']=rock[ROCK].round(10).values.tolist()
        item['pitch_time']=float(rock.t.iloc[-1])
        item['pitch_end']=float(rock.pitch.iloc[-1])
        if item['sign']<0:item['period']=.5*item['pitch_time']
    item.update(radius=rad,effort=float(effort[-1]),path=route.round(11).tolist(),end=tr[-1].tolist(),
        lengths=b.lengths.tolist(),arm_kg=base.tolist(),xyz=joint[-1].tolist(),weight=kg*G0,
        chord=[P*b.lengths[0],Q*b.lengths[1],R],com=cm[-1].tolist(),endpoint=D.tolist(),hard_gap=float(lateral[-1]))
    return item,dict(transforms=tr,angles=ang,link=joint,fraction=alpha,force=force_xyz,moment=moment,
        trace=route,height=cen,theta=np.asarray(item.get('rock',[])))
def routes():
    tr=read_paths();data=[];payload={};summary=[];header=get(ENGINE/'cabinet.json')
    for j,base in enumerate(trial_meta()):
        d,x=make(base,tr)
        summary.append(dict(id=d['id'],source=d['provenance'],mass=d['kg'],stop=d['stop'],tilt=d['tilt'],step=d['step'],gain=d['extra'],
            margin=d['hard_gap']*1000,frames=len(d['path']),cost=d['effort'],rock=len(d.get('rock',[])),mu=d.get('mu',None)))
        data.append(d)
        for k,v in x.items():payload[d['id']+'_'+k]=v
    np.savez_compressed(ENGINE/'motion.npz',**payload)
    meta=dict(frame='hip, m, x forward, y to left, z up',tab=PATH,pitch=ROCK,bounds=TO.tolist(),density=950.,g=G0,
           time='approach and load fractions are quasistatic; pitch time is in seconds after an independent +1 degree release',
           cases=data,source={str(p.relative_to(ROOT)):sha(p) for p in [BW/'approach'/'scenes.json',BW/'approach'/'approach.csv',
              BW/'approach'/'motion.csv',BZ/'scenes.json',BZ/'rock.csv.gz',BZ/'bounds.csv']})
    put(ENGINE/'motion.json',meta)
    load_script('APX_MOTION',meta,WEB/'motion.js')
    dump(CHECK/'tracks.csv',summary)
    print(pd.DataFrame(summary).round(5).to_string(index=False))
if __name__=='__main__':routes()
