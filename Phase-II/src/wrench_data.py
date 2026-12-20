"""BS. Recover actual upper, lower and claw opportunities from licensed poses."""
from mouth_panel import *
from mouth_check import FIELDS_BODY,angular,vol
from scipy.spatial import cKDTree
WSET=bs.BP/'wrench'
FORMAT=['x','y','z']
IDX=['upper','lower','claw']
def mirror(p):return p*[1,-1,1]
def mirror_error():
    return {k:float(cKDTree(a).query(mirror(a))[0].max()) for k,a in
                  [('upper',np.array(OUTLINES['upper_xyz'])),('lower',BOTTOM)]}
def geometry(case,v,y,e,lengths=None):
    n=len(y)
    name=vol.CONFIG[case][0]
    _,bone=vol.pose(angular(name)[e[:,4]],1.,name,True)
    O=vol.geom(name)[0]
    arm=np.where((e[:,0]&1)==0,1.,1.35) if lengths is None else np.asarray(lengths)
    tip=(bone['D']-O)*arm[:,None]+[0,O[1],0]
    tip[:,0]-=v[:,2];tip[:,2]+=v[:,3]
    atlas=y[:,8]+1j*y[:,9]
    orientation=y[:,6]+1j*y[:,7]
    k=y[:,1].astype(int);j=y[:,4].astype(int)
    def cv(q):return q[:,0]+1j*q[:,2]*v[:,6]
    u=HIT[k].copy()
    u[:,[0,2]]=bs.TEETH[bs.SETS[15]][k]
    pivot,d,_,angles=split(DENSE)
    l=d[j]
    first=atlas+orientation*cv(u)
    second=atlas+orientation*(pivot[0]+1j*pivot[1]*v[:,6]+np.exp(1j*y[:,5])*cv(l))
    xyz=np.stack([np.c_[first.real,v[:,6]*u[:,1],first.imag],
          np.c_[second.real,v[:,6]*l[:,1],second.imag],tip],1)
    trans=np.c_[v[:,7],np.ones(n),v[:,8]]
    scale=v[:,4,None]/np.linalg.norm(xyz*trans[:,None,:],axis=2)
    projected=xyz*scale[:,:,None]
    radial=np.linalg.norm(projected-xyz,axis=2)
    assert radial[:,:2].max()<1.e-9
    assert np.all(radial[:,2]<=np.minimum(.085,.045+.025*v[:,4])+2.e-6)
    projected[:,:,1]=abs(projected[:,:,1])
    norm=-projected*trans[:,None,:]**2
    norm/=np.linalg.norm(norm,axis=2,keepdims=True)
    return projected,norm,radial[:,2],scale
def acquire(case,tag,ledger0):
    if tag.startswith('aim'):
        f=CS/(case+'_aim_'+tag[-1]+'.npz')
        with np.load(f) as z:
            ids=z['original'];grade=z['sites'].max(1);k=z['first']
            pos=grade==5
            y=z['witness'][pos]
            ids=ids[pos];arg=k[pos]
        raw=ledger0['query'][ids]
        x=rearrange(raw)[0][np.arange(len(raw)),arg]
    else:
        f=CS/(case+'__'+tag+'.npz')
        with np.load(f) as z:
            g=z['guards'];pos=g[:,0]==5
            y=g[pos];ids=z['ids'][pos]
        x=ledger0['query'][ids]
        arg=np.zeros(len(x),'i4')
    assert get(f.with_suffix('.json'))['sha']==sha(f)
    return x,y,ids,arg
def form():
    extras=pd.read_csv(CS/'clearance.csv.gz').set_index(['case','tag','index'],verify_integrity=True)
    profiles=[];extra=[]
    masses=np.array([an.M0*np.exp(h['mass']) for h in plan()['settings']])
    for case in CASES0:
        data=ledger(case)
        for tag in ['liberal','central','skin','aim2','aim3']:
            x,y,ids,station=acquire(case,tag,data)
            if not len(ids):continue
            e=data['labels'][ids]
            ctx=data['context'][ids]
            g,norm,ray,fac=geometry(case,x,y,e)
            s=np.cbrt(masses[e[:,0]//2]/an.M0)
            ang=np.degrees(np.arccos(np.clip((norm[:,0]*norm[:,1]).sum(1),-1,1)))
            A=np.cross(g[:,0],g[:,1])
            d=pd.DataFrame(dict(case=case,tag=tag,index=ids,station=station,id=np.array(SETTINGS)[e[:,0]//2],
              arm=e[:,0]%2,life=e[:,1],tick=e[:,2],guild=e[:,3],pose=e[:,4],jaw=ctx[:,2],hand=ctx[:,3],
              challenge=ctx[:,4],score=ctx[:,7],radius=x[:,4],linear=s,claw_adjust=ray,tooth_normal_angle=ang))
            p=extras.loc[pd.MultiIndex.from_frame(d[['case','tag','index']])]
            for k in ('id','arm'):np.testing.assert_array_equal(d[k],p[k])
            d[FIELDS_BODY+['angle']]=p[FIELDS_BODY+['angle']].to_numpy()
            d['spacing']=(d.neck_gap>=.15)&(d.arm_neck>.15)&((d.arm_skull>0.)|(d.arm_side>0.))
            d['strict']=d.spacing&(d.upper_ray<=.037)&(d.lower_ray<=.037)&(d.open_ray<1.e-6)
            d['tight']=d.strict&(d.upper_ray<=.015)&(d.lower_ray<=.015)&(d.claw_adjust<=.035)
            d['also_chord']=fac[:,2]
            profiles.append(d)
            extra.append(dict(x=x,guard=y,coords=g,inward=norm,posture=e))
    out=pd.concat(profiles,ignore_index=True)
    assert len(out)==len(extras)
    fields={k:np.concatenate([q[k] for q in extra]) for k in extra[0]}
    fields['coordinates']=fields['coords']/out.radius.to_numpy()[:,None,None]
    t=fields['coordinates'][:,0,[0,2]]-fields['coordinates'][:,1,[0,2]]
    assert (np.linalg.norm(t,axis=1)>1.e-4).all() and (fields['coords'][:,:2,1]>.0001).all()
    return out,fields
def run():
    WSET.mkdir(exist_ok=True,parents=True)
    d,x=form()
    x['caps']=d[['jaw','hand','challenge']].to_numpy()
    d.to_csv(WSET/'contacts.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    meta=dict(n=len(d),mirror=mirror_error(),src=sha(CS/'design.json'),csv=sha(WSET/'contacts.csv.gz'),
        panels=IDX,stored='coords in reference metres, coordinates divided by ellipsoid transverse radius',
        group='positive lateral side stored, mirror to generate the other side. projected tip after terminal radial adjustment.')
    checkpointer(WSET/'points.npz',meta,x)
    print(meta)
    print(d.groupby(['case','tag']).agg(n=('arm','size'),control=('strict','sum'),tight=('tight','sum'),
             adjustment=('claw_adjust','median'),peak=('claw_adjust','max'),phi=('tooth_normal_angle','median')))
def database():
    f=WSET/'points.npz';data=WSET/'contacts.csv.gz';h=get(f.with_suffix('.json'))
    assert h['sha']==sha(f) and h['csv']==sha(data)
    df=pd.read_csv(data)
    with np.load(f) as z:return df,{k:z[k] for k in z.files}
if __name__=='__main__':run()
