"""Verify the 38 offline animation streams against each original time series before release."""
from pathlib import Path
import os,sys,base64,gzip,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
def check():
    LIB=Path(os.environ['APEX_MODEL']);pub=Path(os.getenv('APEX_PUBLIC_TEST',ROOT/'publication'))
    sec=(pub/'web/APEX_MOVEMENT.js').read_text('utf8').strip()
    assert sec.startswith('window.APEX_MOVEMENT=')and sec[-1]==';'
    d=json.loads(sec.split('=',1)[1][:-1])
    poses=np.frombuffer(gzip.decompress(base64.b64decode(d['data'])),'<i2')
    assert poses.nbytes==d['bytes'] and len(d['tracks'])==38
    end=0;summary=[]
    def maxabs(v,u):return float(np.max(abs(np.asarray(v)-u)))
    for k,r in d['tracks'].items():
        if k in ('free','hinge'):
            path=LIB/'sources'/('Stan_'+k+'.npz')
        elif k.startswith('B17'):
            _,b,g=k.split('_')
            path=RES/'smooth17/runs'/f'N_P01_{b}_{g}_local/trace.npz'
        elif k.startswith('L16'):
            _,b,g=k.split('_')
            path=RES/'corridor16c/runs'/f'N_P01_{b}_{g}_local/trace.npz'
        elif k.startswith('M14'):
            _,b,g=k.split('_')
            path=RES/('coverage14'if b=='U'else'gradient14')/'runs'/f'N_P01_{b}_{g}_local/trace.npz'
        else:path=RES/'factor12/runs'/('N_P01_'+k+'_local/trace.npz')
        assert r['offset']==end and r['sha256']==sha(path)
        n=r['n'];z=poses[end:end+n*147].reshape(n,21,7);end+=n*147
        with np.load(path)as raw:
            ts=raw['time'][:n]
            assert maxabs(ts,.0001+.005*np.arange(n))<1.e-8
            if k in ('free','hinge'):x=raw['transform'];stress=raw['stress_l']
            else:
                names=list(raw['bodies']);x=raw['states'][:n,[names.index(a)for a in d['bodies']],:7];stress=raw['stress'][:n]
            assert np.allclose(ts[[0,-1]],[r['t0'],r['t1']],rtol=1.e-12)
            assert maxabs(x[:,0,0],r['track'])<.00000051
            u=x[:,:,:3].copy();u[:,:,0]-=x[:,0,0,None]
            err=maxabs(u,z[:,:,:3]/3000)
            # Compare orientations with the chord distance between unit quaternion pairs.
            def unit(q):return q/np.linalg.norm(q,axis=2,keepdims=True)
            a=unit(x[:,:,3:7]);b=unit(z[:,:,3:7].astype(float))
            gap=np.minimum(np.linalg.norm(a-b,axis=2),np.linalg.norm(a+b,axis=2))
            angle=float(4*np.degrees(np.arcsin(np.max(gap)/2)))
            assert err<.000167 and angle<.0036
            code=np.column_stack([np.maximum(stress[:,c],stress[:,c+3])for c in (2,0,1)])
            assert maxabs(code,r['s'])<.00005001
            assert maxabs(raw['grf'][:n,[2,7]]/(7206.495718438044*9.81),r['contact'])<.00005001
        summary.append(dict(track=k,samples=n,t0=r['t0'],t1=r['t1'],coordinate_error_m=err,orientation_error_deg=angle,sha256=sha(path)))
    assert end==len(poses)
    assert sum(r['samples'] for r in summary)==15072
    table(LOG/'motion_integrity.csv',summary)
    print(len(summary),end//147,max(r['coordinate_error_m'] for r in summary),max(r['orientation_error_deg']for r in summary))
if __name__=='__main__':check()