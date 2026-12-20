"""Build the offline instrument. Every array is a deterministic view on a retained result.
No web requests are made by this exporter or by the released laboratory.
"""
from dynamics import *
from challenges import CH, TESTS
from allocation import FD
from rings import get_masks,source,describe
from uncertainty import EXAMPLES
from ode import BLABEL
import gzip,base64,zlib
AS=LAB/'assets'
BROWSER_NAMES=['股段','胫段','跖段']
LABELS=['右股段','右胫段','右跖段','左股段','左胫段','左跖段']
def slim(x):
    return json.dumps(x,default=pyval,allow_nan=False,separators=(',',':'),ensure_ascii=False)
def pack(name,blocks,metadata=None):
    buf=bytearray();keys={}
    for key,arr in blocks.items():
        a=np.ascontiguousarray(arr)
        assert str(a.dtype) in ('uint8','uint16','uint32','int16','int32','float32','float64')
        while len(buf)%8:buf.append(0)
        keys[key]=[str(a.dtype),len(buf),a.size,a.shape]
        buf.extend(a.tobytes())
    compressed=gzip.compress(buf,compresslevel=6,mtime=0)
    base=base64.b64encode(compressed).decode()
    code='window.APEX_FILES=window.APEX_FILES||{};window.APEX_FILES['+slim(name)+']='+slim(dict(info=metadata,fields=keys,length=len(buf),encoded=base))+';'
    path=AS/(name+'.js')
    stage=path.with_suffix('.tmp')
    stage.write_text(code,'utf8');stage.replace(path)
    print(name,len(buf),len(compressed),flush=True)
    return dict(path=path.relative_to(ROOT).as_posix(),n_bytes=path.stat().st_size,uncompressed=len(buf),sha256=sha(path))
def mesh():
    z=np.load(W/'visual.npz')
    blocks={};err=0.
    for i,tag in enumerate(BODY):
        v=z[tag+'_v']
        approx=np.rint(v*3200)
        assert abs(approx).max()<=32767
        blocks[f'v{i}']=approx.astype('i2');blocks[f'f{i}']=z[tag+'_f'].astype('u4' if len(v)>65535 else 'u2')
        blocks[f'a{i}']=np.rint(z[tag+'_ao']*255).astype('u1');blocks[f'g{i}']=z[tag+'_g'].astype('u1')
        err=max(err,abs(approx/3200.-v).max())
    return pack('mesh',blocks,dict(scale=3200.,maxError=err))
def registry():
    plans=readj(FD/'plans.json')['designs']
    animals={
     'Stan':dict(label='Stan',sub='BHI 3033',cn='参考重建',description='Sellers 的 21 刚体重建，采用原始的慢态或高速控制。',pattern='control',area=[1.,1.,1.]),
     'F20':dict(label='F20',sub='股段改型',cn='单处改型',description='股段改为单腔截面，三对腿骨之间调整材料分配。胫、跖段沿用原有内部结构。',pattern='femur',area=plans['femur_120']['area']),
     'A20':dict(label='A20',sub='三段改型',cn='单腔假说',description='股、胫、跖均改为单腔截面。改变胫跖内部结构是一项额外假设。',pattern='wide_box',area=plans['wide_box_120']['area'])}
    tests={'nominal':'慢态 S4','fast_template':'高速 S5','mu065':'低摩擦 μ 0.65','dt050':'半步长 0.05 ms','drive0995':'肌力 −0.5%'}
    for i,(k,row) in enumerate(animals.items()):
        z=CH/'ode'/f'{k}_nominal_local'
        row['a']=readj(z/'meta.json')['a']
        row['records']={s:dict(base=CH/'ode',prefix=f'{k}_{s}_') for s in tests}
        row['load']='Stan' if k=='Stan' else ('femur_120_local_combined' if k=='F20' else 'wide_box_120_local_combined')
    if (RES/'showcase.json').is_file():
        for name,spec in readj(RES/'showcase.json').items():
            row={k:v for k,v in spec.items() if k!='records'}
            row['records']={k:dict(paths={m:ROOT/p for m,p in cfg.items()}) for k,cfg in spec['records'].items()}
            animals[name]=row
    return animals,tests
def folder(paths,mode):
    return paths['paths'][mode] if 'paths' in paths else paths['base']/(paths['prefix']+mode)
def animation(n,test,paths,M):
    ans={};data={};source={};z0=None
    for mode,short in [('published','p'),('local','l')]:
        p=folder(paths,mode)
        source[mode]=p.relative_to(ROOT).as_posix()
        meta=readj(p/'meta.json');r=meta.get('summary',meta)
        z=np.load(p/'trace.npz')
        idx=[list(z['shafts']).index(k) for k in BONES]
        t=z['time'];K=len(t)
        if z0 is not None:
            assert np.array_equal(t,z0['time']) and np.array_equal(z0['states'],z['states'])
        z0=z
        ans[short]={k:r[k] for k in ['time_s','target_s','steps','mean_mps','mechanical_COT','travel_m','completed','upright','mass_kg','peak_MPa','peak_N_BW','metabolic_J','mechanical_J','route_samples','pass','reason','period']}
        ans[short].update(MPa=[r[f'peak{q}'] for q in idx],peakt=[r[f'time{q}'] for q in idx])
        data[short]=z['stress'][:,idx].astype('f4')
    return pack_motion(n,test,source,z0,t,ans,data,M)
def pack_motion(n,test,source,z0,t,ans,data,M):
    state=z0['states'][:,[list(z0['bodies']).index(v) for v in BODY]]
    com=(state[:,:,:3]*M[None,:,None]).sum(1)/M.sum()
    body=state[:,:,:7].copy();track=body[:,0,0].copy()
    body[:,:,0]-=track[:,None]
    # Ensure successive quaternions choose the same hemisphere; q and -q encode identical poses.
    q=body[:,:,3:7];sign=(q[:-1]*q[1:]).sum(-1)<0
    q[1:]*=np.cumprod(np.where(sign,-1.,1.),axis=0)[:,:,None]
    sc=np.array([2500.]*3+[32767.]*4);packed=np.rint(body*sc)
    assert abs(packed).max()<=32767
    data['body']=packed.astype('i2')
    ground=z0['grf']
    data['t']=t.astype('f4')
    data['read']=np.c_[track,state[:,0,7],com,ground[:,2],ground[:,7],z0['energy'],ground[:,0],ground[:,1],ground[:,5],ground[:,6]].astype('f4')
    # Centres of pressure are undefined off the floor. Use zero location and hide by Fz.
    cp=np.zeros((len(track),4))
    for j in [0,1]:
        G=ground[:,5*j:5*j+5];keep=G[:,2]>100.
        cp[keep,2*j:2*j+2]=G[keep,3:5]/G[keep,2:3];cp[keep,2*j]-=track[keep]
    data['cop']=cp.astype('f4')
    ans.update(source=source,frames=len(t),inter_s=float(t[1]-t[0]),scale=2500.,max_m=abs(packed[:,:,:3]/2500.-body[:,:,:3]).max())
    return pack(n+'_'+test,data),ans
def raw_loads(src):
    if src=='Stan':f=RES/'axes/4_wrenches.npz'
    else:f=RES/'captured'/src/'raw.npz'
    z=np.load(f)
    raw=z['raw'];lst=list(z['names'])
    for n in BONES:
        b=GS.find("JOINT[@ID='"+n+"']")
        Q=raw[:,lst.index(n)];F=Q[:,4:7];T=Q[:,7:10]-np.cross(Q[:,10:13],F)
        R=Rotation.from_quat(Q[:,:4],scalar_first=True).as_matrix();S=matq(b.get('StressOrientation'))
        a=[]
        for m in ['p','l']:
            Qm=S@R if m=='p' else (R@S).transpose(0,2,1)
            v=np.c_[np.einsum('tij,tj->ti',Qm,F)[:,2],np.einsum('tij,tj->ti',Qm,T)[:,:2]]
            a.append(sosfilt(butter(2,5.,fs=10000.,output='sos'),v,axis=0))
        yield a
def sections(name,animal):
    meta=[];data={}
    for j,((mask,dx),blocks) in enumerate(zip(get_masks(animal['pattern']),raw_loads(animal['load']))):
        n=BONES[j];k=j%3;px=dx*np.sqrt(animal['area'][k])
        y,x=np.where(mask);cx=x.mean();cy=y.mean()
        p=np.c_[x-cx,y-cy]*px
        G=np.c_[np.ones(len(p)),p[:,1],-p[:,0]]
        B=np.linalg.solve((G.T@G)*px**2,G.T).T*1.e-6
        boundary=ConvexHull(p).vertices
        data[f'xy{j}']=np.c_[x,y].astype('u1')
        data[f'B{j}']=B.astype('f4')
        data[f'e{j}']=boundary.astype('u2')
        meta.append(dict(size=px,area=px*px*len(x),ctr=[cx,cy],span=(np.ptp(p,0)+px).tolist(),N=len(x)))
        for mode,L in zip(['p','l'],blocks):
            # Position/time brush uses 200 Hz. Exact extrema for the width experiment
            # are retained through the convex hull of the full 10 kHz stress contributions.
            signal=L[::50]
            br=B[boundary]
            hh=L[ConvexHull(L).vertices]
            raw=(hh[:,None,:]*br[None,:,:]).reshape(-1,3)
            vv=ConvexHull(np.r_[raw,-raw]).vertices
            support=raw[np.unique(vv%len(raw))]
            data[mode+str(j)]=signal.astype('f4')
            data['max'+mode+str(j)]=support.astype('f4')
            actual=abs(support.sum(1)).max()
            expected=animal['clips']['nominal'][mode]['MPa'][j]
            assert abs(actual-expected)<1.e-5,(n,name,mode,actual,expected)
    return pack('sections_'+name,data,meta)

def catalogue():
    A,labels=ids()
    d=np.load(RES/'dynamic.npz')
    C=np.load(RES/'contact/compatibility.npz')
    h=np.load(RES/'holdout/metrics.npz')
    Q=evaluate(A,detail=True)
    flags=(d['feasible']*1+d['strict']*2+d['front']*4+d['relaxed']*8+
           (h['intersection']&h['all_valid'])*16+((C['Y'][:,0]<=.010)&(C['Y'][:,5]<=.2))*32).astype('u1')
    tags=sorted(set([n[:3] for n in labels[1:]]))
    inds=np.array([0]+[tags.index(n[:3])+1 for n in labels[1:]],'u1')
    num=np.array([0]+[int(n[4:]) for n in labels[1:]],'u4')
    dat=dict(A=A.T.astype('f4'),Y=np.c_[d['Y'].T,Q['mass'],Q['length'],d['floor'],Q['yaw'],Q['close_s'],C['Y'][:,0:1]*1000,C['Y'][:,5:6]].astype('f4'),
         flag=flags,tag=inds,num=num)
    audit={r['tag']:dict(r=r['reason'],t=float(r['time_s'])) for r in readtab(RES/'fullbody/short.csv')}
    for r in readtab(RES/'survivors/unadjusted.csv'):
        if r['tag'] not in audit:audit[r['tag']]=dict(r=r['reason'],t=float(r['time_s']),local=True)
    return pack('pool',dat,dict(count=len(labels),prefix=['Stan']+tags,cols=dat['Y'].shape[1],audit=audit,
         pick=[int(np.flatnonzero(labels==k)[0]) for k in EXAMPLES]))
def rigdata(a):
    rr=scalar_rig(a)
    return dict(mass=rr['M'],P=rr['P'],ag=rr['Ag'],anchors=rr['pivots'],rest=rr['new'],id=rr['parents'],
                msum=rr['M'].sum(),center=rr['cm'],yaw=rr['full_I'][2,2])
def run():
    AS.mkdir(exist_ok=True,parents=True)
    assets=[];animals,tests=registry()
    disk=RES/'disk_contact/reports'
    if (disk/'Stan_nominal_1e-11_local/trace.npz').is_file():
        tests['disk']='S4 · 圆盘摩擦'
        for n,reg in animals.items():reg['records']['disk']=dict(base=disk,prefix=n+'_nominal_1e-11_')
    if '--update' not in sys.argv:assets.extend([mesh(),catalogue()])
    for k,an in animals.items():
        an['rig']=rigdata(np.asarray(an['a']))
        clips={}
        for test,ptr in an.pop('records').items():
            a,clip=animation(k,test,ptr,an['rig']['mass'])
            assets.append(a);clips[test]=clip
        an['clips']=clips
        if an.get('load'):assets.append(sections(k,an))
    structure=[]
    for nm in BONES:
        j=GS.find("JOINT[@ID='"+nm+"']")
        i=ID[j.get('Body1ID')]
        structure.append(dict(body=i,end=ID[j.get('Body2ID')],local=xyz(j.get('StressOrigin')),axes=matq(j.get('StressOrientation'))))
    controls=readj(RES/'controllers/report.json')['by_shape']
    if (RES/'concept_controls/report.json').is_file():controls.update(readj(RES/'concept_controls/report.json')['by_shape'])
    info=dict(animals=animals,tests=tests,names=BODY,static=STATIC,hip=H0[2],group=[group(x) for x in BODY],
          bone=BONES,labels=LABELS,shaft=structure,reference=X0,params=[r[1] for r in VARS],ledger=[U,K,P,M],piv=PIV,
          assembly=[r[1] for r in R],baseGroups=geom(X0)['groups'],challenges=readtab(CH/'paired.csv')+([r for r in readtab(RES/'concepts/paired.csv') if r['test']!='limit100'] if (RES/'concepts/paired.csv').is_file() else []),
          controllers=controls,activity=readj(CH/'summary.json'),design=readj(RES/'screen.json'),
          scale_g=g,ref_M=M0,colors=['#55d2c6','#ffe3aa','#d79bdd'],
          threshold={'4':3.6035,'5':10.0001},metrics=METRICS,version='1.1')
    (AS/'catalog.js').write_text('window.APEX='+slim(info)+';','utf8')
    print('catalog ready',len(animals),sum(len(a['clips']) for a in animals.values()),flush=True)
    writej(RES/'lab_data.json',dict(files=[dict(path=v.name,bytes=v.stat().st_size,sha256=sha(v)) for v in sorted(AS.glob('*.js'))],
                 payload=sum(v.stat().st_size for v in AS.glob('*.js')),subjects=list(animals),scenarios=tests))
if __name__=='__main__':run()
