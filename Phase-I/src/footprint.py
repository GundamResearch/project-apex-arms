"""Necessary support bounds, not a solved inverse control. Read docs/足底支承界限.md."""
from world_balance import prepare,fb
from common import *
import argparse, tempfile,subprocess
from concurrent.futures import ThreadPoolExecutor
from monitor import Meter
OUT=RES/'footprint';PR=RES/'world'
DT=.0001;WEIGHT=7206.495718438044*9.81;WINDOWS=[5,25,50,100]
theta=np.arange(32)*np.pi/16.;DIRECTIONS=np.column_stack([np.cos(theta),np.sin(theta)])
def plan():
    obj=dict(previous=sha(PR/'protocol.json'),rule=sha(ROOT/'docs/足底支承界限.md'),windows=WINDOWS,mu=.85,
         bins=32,drive=sha(fb.DATA),builder=sha(ROOT/'tools/build_footprint.py'),
         programs={k:sha(ROOT/f'third_party/footprint_{k}.exe') for k in ['box','disk']},
         schedule=readj(PR/'protocol.json')['schedule'])
    p=OUT/'protocol.json'
    if p.exists():assert readj(p)==obj
    else:writej(p,obj);checkpoint('footprint_lock',n=len(obj['schedule']),sha=sha(p))
    return obj
def acquire(task):
    k,c,gnd=task
    ident,prev,xml,ctrl=prepare((k,c,gnd,'hinge'))
    audit=readj(PR/'hinge'/ident/'audit.json')
    assert hashlib.sha256(xml).hexdigest()==audit['xml']
    ex=ROOT/'third_party'/f'footprint_{gnd}.exe'
    target=OUT/'trials'/ident;target.mkdir(exist_ok=True,parents=True)
    rec=target/'audit.json';pts=target/'patch.npz'
    sig=hashlib.sha256(xml+ctrl+sha(ex).encode()+audit['history'].encode()).hexdigest()
    if rec.exists() and pts.exists():
        r=readj(rec)
        if r['sig']==sig and r['archive']==sha(pts):return r
    t=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=W,prefix='apx_patch_') as a:
        w=Path(a)
        (w/'src.xml').write_bytes(xml);(w/'trace.flag').write_text('50')
        if ctrl:(w/'feedback.f64').write_bytes(ctrl)
        proc=subprocess.run([ex,'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=w,capture_output=True,
           timeout=600,check=True,env=dict(os.environ,APEX_CONE_EPS='1e-11'))
        (target/'solver.log').write_bytes(proc.stdout+proc.stderr)
        assert sha(w/'ground.f64')==audit['sha256_tick'] and sha(w/'world.f64')==audit['sha256_aux']
        played=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
        with np.load(prev/'trace.npz') as z:
            for var,sl in [('time',played[:,0]),('states',played[:,1:274].reshape(-1,21,13)),('grf',played[:,280:290]),('stress',played[:,274:280]),('energy',played[:,290:])]:
                assert np.array_equal(z[var],sl),(ident,var)
        x=np.fromfile(w/'patch.f64','<f8').reshape(-1,7);idx=x[:,0].astype(np.int32)
        assert np.array_equal(x[:,0],idx) and len(x)==audit['points'] and (np.diff(idx)>=0).all()
        assert np.isfinite(x).all() and idx.min()>=1 and idx.max()<=audit['steps']
        np.savez_compressed(pts,tick=idx,position=x[:,1:4],force=x[:,4:])
        r=dict(key=k,control=c,contact=gnd,id=ident,xml=audit['xml'],sig=sig,archive=sha(pts),tick=audit['sha256_tick'],
              aux=audit['sha256_aux'],frames=len(played),steps=audit['steps'],points=len(x),time_s=audit['time_s'],
              nonconv=audit['nonconv'],elapsed=time.perf_counter()-t)
    writej(rec,r)
    return r
def fold(x,size):
    n=len(x)//size
    return x[:n*size].reshape((n,size)+x.shape[1:]).sum(1)
def assess(r):
    k,c,gnd,ident=(r[i] for i in ['key','control','contact','id'])
    folder=OUT/'trials'/ident
    bound=(np.sqrt(2) if gnd=='box' else 1.)*.85
    with np.load(folder/'patch.npz') as z:tick=z['tick'];p=z['position'];f=z['force']
    with np.load(PR/'hinge'/ident/'impulses.npz') as z:
        n=len(z['post'])-1
        assert np.all(z['steps'][1:n+1]==50)
        ground=z['integrated'][1:n+1];reactions=z['extra'][1:n+1,3:6]
        dH=np.diff(z['H'][1:],axis=0);dP=np.diff(z['P'][1:],axis=0)
        assert len(dH)==n and len(dP)==n
    dP[:,2]+=.005*WEIGHT
    dH[:,:2]-=ground[:,6:8]
    force_error=np.max(abs(dP-ground[:,:3]))
    assert force_error<1.e-5,force_error
    idx0=(tick-2)//50
    take=(idx0>=0)&(idx0<n);idx=idx0[take];p=p[take];f=f[take]
    present,start=np.unique(idx,return_index=True)
    # Check aggregate force AND fixed-origin torque in all complete intervals without head or tail contact.
    wrench=np.zeros((n,6));wrench[present]=np.add.reduceat(np.column_stack([f,np.cross(p,f)]),start,axis=0)*DT
    err=np.max(abs(wrench[ground[:,22]==0]-ground[ground[:,22]==0,:6]))
    assert err<1.e-4,(ident,err)
    # Stream the support function to avoid holding all contact-by-direction pairs.
    limits=np.full((n,len(DIRECTIONS)),-np.inf,dtype=float)
    for a in range(0,len(DIRECTIONS),4):
        value=p[:,:2]@DIRECTIONS[a:a+4].T+bound*np.abs(p[:,2,None])
        limits[present,a:a+4]=np.maximum.reduceat(value,start,axis=0)
    summaries=[];out=dict(directions=DIRECTIONS)
    for dt in WINDOWS:
        size=dt//5;num=n//size;key='w'+str(dt)+'_'
        b=limits[:num*size].reshape(num,size,-1).max(1)
        x=fold(ground,size)
        J=x[:,2]
        eligible=(J>(.05*WEIGHT*dt/1000))&np.isfinite(b[:,0])&(x[:,22]==0.)
        assert np.any(eligible)
        joints=[x[:,3:6],x[:,3:6]+fold(reactions,size),fold(dH,size)]
        cop=np.stack([np.column_stack([-a[:,1],a[:,0]]) for a in joints],axis=1)
        cop=cop[eligible]/J[eligible,None,None]
        diff=cop@DIRECTIONS.T-b[eligible,None,:]
        gaps=diff.max(2);lateral=diff[:,:,[8,24]].max(2)
        weights=J[eligible]
        out.update({key+tag:a for tag,a in dict(index=np.where(eligible)[0],normal=weights,xy=cop,bound=b[eligible],gap=gaps,lateral=lateral,arg=diff.argmax(2)).items()})
        for j,code in enumerate(['ground','replace','internal']):
            values=gaps[:,j];lat=lateral[:,j]
            a=dict(key=k,control=c,contact=gnd,ms=dt,model=code,total=num,n=len(values),outside=int(sum(values>.001)),
                share=np.mean(values>.001),normal=weights.sum(),weighted=weights[values>.001].sum()/weights.sum(),
                p10=np.mean(values>.010),p50=np.mean(values>.050),lat=np.mean(lat>.001),
                lat50=np.mean(lat>.050),max_signed=values.max(),median=np.median(np.maximum(0,values)),p95=np.percentile(np.maximum(0,values),95),
                dp_error=force_error,point_error=err)
            summaries.append(a)
    np.savez_compressed(folder/'limits.npz',**out)
    return summaries
def main(jobs,preview):
    t=time.perf_counter();fb.set_reference();p=plan()
    tasks=p['schedule'] if not preview else p['schedule'][:4]
    data=[];rows=[]
    with Meter('footprint',.5) as m,ThreadPoolExecutor(jobs) as pool:
        m.stage='patch'
        for r in pool.map(acquire,tasks):
            data.append(r);batch=assess(r);rows.extend(batch)
            print(r['id'],r['points'],[(a['model'],a['outside'],a['n'],round(a['median'],4)) for a in batch if a['ms']==50],flush=True)
            if not preview:
                table(OUT/'runs.csv',data);table(OUT/'bounds.csv',rows)
    if not preview:
        q=dict(n=len(data),steps=sum(a['steps'] for a in data),frames=sum(a['frames'] for a in data),points=sum(a['points'] for a in data),
           nonconv=sum(a['nonconv'] for a in data),windows=sum(a['n'] for a in rows if a['model']=='internal'),
           max_control_mm=max(a['max_signed'] for a in rows if a['model']=='ground')*1000,protocol=sha(OUT/'protocol.json'),elapsed=time.perf_counter()-t)
        writej(OUT/'summary.json',q);print(q);checkpoint('footprint',**q)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--threads',type=int,default=6);ap.add_argument('--preview',action='store_true')
    args=ap.parse_args();main(args.threads,args.preview)
