"""Offline data for the solid viewer. Each face vertex stores a midplane
Cauchy-stress influence matrix from the d mesh. Shared node values are averaged
for rendering. No axial distribution is fabricated on the exposed sidewall.
"""
from make29 import *
from study31 import DESIGNS31,DESIGNS27,DESIGNS,DATA25,DATA27,DATA31
from motion24 import NAMES,filt
import base64,gzip,hashlib
from concurrent.futures import ThreadPoolExecutor
ROOT=OUT.parents[1]
WEB=ROOT/'publication'/'web'
ALL32={25:DESIGNS,27:DESIGNS27,31:DESIGNS31}
def averaged(qs,nt=128,nr=5,sub=2):
    cap=center29(qs)[0]
    p=np.linspace(-1.,1.,sub+1)
    n=nt*sub;m=nr*sub+1
    Y=np.arange(nr)[:,None]*sub+np.arange(sub+1)
    X=(np.arange(nt)[:,None]*sub+np.arange(sub+1))%n
    idx=(Y[:,None,:,None]*n+X[None,:,None,:]).reshape(-1)
    k=np.bincount(idx)
    out=[]
    for q in qs:
        pos,res,_=sample29(q,cap,(p,p))
        means=np.zeros((m*n,38))
        val=np.column_stack([pos.real,pos.imag,res.reshape(-1,36)])
        np.add.at(means,idx,val)
        means/=k[:,None]
        assert abs(means[idx,:2]-val[:,:2]).max()<1e-8
        out.append(means.reshape(m,n,38))
    return np.stack(out)
def fields(b,j,sub=2):
    return averaged(read29(b,j,'d'),sub=sub)
def rawcase(study,b,law,which='P01'):
    folder={25:DATA25,27:DATA27,31:DATA31}[study]
    name='K_'+which+'_'+b+'_'+law
    p=folder/'runs'/name
    meta=jread(p/'meta.json')
    assert meta['two_seconds']and meta['converged'] and meta['us']==50
    assert sha(p/'trace.npz')==meta['trace_sha']and sha(p/'loads.npz')==meta['load_sha']
    with np.load(p/'trace.npz')as f:
        names=list(f['bodies'])
        t=f['time'][:400]
        states=f['states'][:400].copy()
    assert np.max(abs(np.arange(400)*.005+.00005-t))<1.e-9
    with np.load(p/'loads.npz')as f:
        wrench=filt(f['wrench'],50)
    return meta,names,states,wrench
def panel32(arg):
    study,b,law,body=arg
    meta,names,states,wrench=rawcase(study,b,law)
    pose=states[:,[names.index(k)for k in body],:]
    tr=pose[:,0,0].copy();pose[:,:,0]-=tr[:,None]
    q=pose[:,:,3:];q/=np.linalg.norm(q,axis=2)[:,:,None]
    q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(2)<0,-1.,1.),axis=0)[:,:,None]
    return str(study)+'_'+b+'_'+law,dict(trial=meta['trial'],loadSHA=meta['load_sha'],traceSHA=meta['trace_sha'],
               whole10=bool(meta['comparable'])),np.column_stack([tr,pose.reshape(400,-1),wrench[::100].reshape(400,-1)])
def make32():
    cfg=json.loads((WEB/'APEX_MOVEMENT.js').read_text('utf8').split('=',1)[1].strip(';\n '))
    assert np.max(abs(np.asarray(cfg['models']['S']['ag'])-np.eye(3)))<1e-9
    assert np.max(abs(np.asarray(cfg['models']['S']['trunkDelta'])))<1.e-9
    blobs=[];pos=0
    def pack(matrix):
        nonlocal pos
        a=np.ascontiguousarray(matrix.astype('<f4'))
        assert np.isfinite(a).all()
        meta=dict(start=pos,length=a.size,shape=a.shape)
        pos+=a.size;blobs.append(a.tobytes());return meta
    obj=dict(order=[int(u)for u in NAMES],models=ALL32,bodies=cfg['bodies'],groups=cfg['groups'],maps={},trials={},case='P01',stride=100)
    assert list(NAMES)==[0,2,3,5]
    tasks=[(s,b,l,cfg['bodies'])for s,bs in ALL32.items()for b in bs for l in ('box','disk')]
    records={}
    with ThreadPoolExecutor(5)as pool:
        for key,meta,matrix in pool.map(panel32,tasks):
            obj['trials'][key]=dict(**meta,**pack(matrix))
            records[key]=matrix
    stats=[];fieldsPacked={}
    for b,j in itertools.product(sorted({b for bs in ALL32.values()for b in bs}),(5,3)):
        shape=canonical(b,j)
        if (shape,j) not in fieldsPacked:
            arr=fields(b,j)
            encoded=pack(arr);fieldsPacked[(shape,j)]=(arr,encoded)
        arr,encoded=fieldsPacked[shape,j]
        F=arr[...,2:].reshape(-1,6,6)
        obj['maps'][b+'_'+str(j)]=encoded
        d=F.astype('f4').astype('f8')
        check=0;err=0.
        for lab,m in records.items():
            if lab.split('_')[1]!=b:continue
            for ix,k in enumerate(NAMES):
                if k not in (j,j-3):continue
                w=m[::37,148+ix*6:154+ix*6].copy()
                if k<3:w[:,[1,3,5]]*=-1
                for val in w:
                    a=np.linalg.norm((F@val)@Mises().T,axis=1)
                    c=np.linalg.norm((d@val.astype('f4').astype('f8'))@Mises().T,axis=1)
                    err=max(err,float(np.max(abs(a-c))));check+=len(a)
        assert err<.0001
        stats.append(dict(body=b,j=j,points=len(F),checks=check,float_error_MPa=err))
    raw=b''.join(blobs)
    obj['size']=len(raw);obj['rawSHA']=hashlib.sha256(raw).hexdigest()
    obj['payload']=base64.b64encode(gzip.compress(raw,compresslevel=6,mtime=0)).decode('ascii')
    loc=WEB/'APEX_SOLID.js'
    loc.write_text('window.APEX_SOLID='+json.dumps(obj,separators=(',',':'),ensure_ascii=True,allow_nan=False)+';\n','ascii')
    csvout('32_web.csv',stats)
    out=dict(trials=len(tasks),frames=len(tasks)*400,fields=len(fieldsPacked),stored=len(raw),JS=loc.stat().st_size,
         checks=sum(z['checks']for z in stats),max_MPa=max(z['float_error_MPa']for z in stats),raw_sha=obj['rawSHA'],sha=sha(loc))
    djson('32_web.json',out);print(out)
if __name__=='__main__':make32()
