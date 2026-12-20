"""Serve unassisted feedback experiments in the web lab. Signals sampled at the last known update."""
from lab_data import *
from validation_data import refresh
from scipy.spatial.transform import Rotation
import argparse,itertools
ANIMALS=['Stan-H0','RC3B-H0']
def primary(k):
    p=RES/('factorial/ode' if k=='Stan-H0'else'respace/validation/ode')/(k+'_P00_box_local')
    a=np.array(readj(p/'meta.json')['a'])
    return dict(a=a,rig=rigdata(a))
def episode(root,item):
    path=root/'check'/item['id'];source=path/'trace.npz';a=readj(path/'audit.json')
    with np.load(source)as z:
        t=z['time'];tr=z['states'][:,list(z['bodies']).index('Trunk')]
        pos=z['states'][:,[list(z['bodies']).index(b)for b in BODY],:7]
        r=Rotation.from_quat(tr[:,3:7],scalar_first=True).as_matrix()
        pitch=np.degrees(np.arcsin(-r[:,2,0]));roll=np.degrees(np.arcsin(r[:,2,1]));yaw=np.degrees(np.arctan2(-r[:,0,1],r[:,1,1]))
        signal=z['sensors']
        idx=np.searchsorted(signal[:,0],t,side='right')-1
        assert idx.min()==0 and abs(signal[idx,0]-t).max()<.00201
        u=signal[idx,9:].reshape(len(idx),2,-1)
        if u.shape[2]==2:u=np.pad(u,((0,0),(0,0),(0,1)))
        arr=np.column_stack((t,tr[:,:3],pitch,roll,yaw,z['angle'],z['grf'][:,[2,7]],z['stress'].max(axis=1),signal[idx,0],u.reshape(len(idx),6)))
        p=pos.astype('f4')
        err=abs(p-pos).max()
        assert err<2.e-6
    info={k:a[k]for k in ('id','num','key','target','steps','time_s','pose_time','arm','contact','wrap','peak','rms','speed','angle_max','nonconv','route','retry','max_command','E0','dVy','dWx','dWz','complete','matched','stable','stop','success','under')}
    info.update(n=len(t),sha=sha(source))
    return info,dict(p=p,read=arr),dict(id=item['id'],frames=len(t),poses=len(t)*21,sha=info['sha'],pos_error=err)
def build(partial):
    keys={'B':'attitude'}if partial else {'B':'attitude','H':'hip'}
    catalog={};archives={};data=[];files=[]
    for tag,folder in keys.items():
        root=RES/folder;sel=readj(root/'selection.json');summary=readj(root/'summary.json')
        ids=list(dict.fromkeys(sel['elites'][k][0]for k in ANIMALS))
        rows=readtab(root/'check.csv')
        def identify(a):
            return (int(a['num']),a['key'],a['arm'],a['contact'],a['wrap'])
        def mode(r):
            return r['mode'] if tag=='H' else ('full' if r['on']=='True'else'off')
        modes=['off','base','full'] if tag=='H' else ['off','full']
        genes=readtab(root/'genomes.csv');pairs=readtab(root/'training_pairs.csv')
        hist=[]
        for b in range(1+int(genes[-1]['block'])):
            hi=max(int(x['num'])for x in genes if int(x['block'])==b)
            best={k:max(float(a['posture'])for a in pairs if a['key']==k and int(a['num'])<=hi)for k in ANIMALS}
            hist.append(dict(block=b,n=hi,**best))
        archives[tag]=dict(elite={k:sel['elites'][k][0]for k in ANIMALS},ids=ids,modes=modes,summary=summary,hist=hist)
        for key in itertools.product(ids,ANIMALS,'PQ',['box','disk'],['original','balanced']):
            n,k,arm,law,wrap=key
            group=[q for q in rows if identify(q)==key]
            assert len(group)==len(modes) and len({a['xml']for a in group})==1
            name='_'.join([tag+str(n),k.replace('-','_'),arm,law,wrap])
            fields={};obs={};keys2={}
            for item in group:
                x=mode(item);info,arrays,record=episode(root,item);obs[x]=info
                fields.update({x+'_'+label:v for label,v in arrays.items()})
                keys2[x]=arrays['p'][:10];data.append(dict(stream=name,mode=x,branch=tag,**record))
            for f in keys2.values():assert np.array_equal(f,keys2['off'])
            info=dict(ident=name,settings=obs,**primary(k))
            rec=pack('control_'+name,fields,info);files.append(rec)
            catalog[name]=dict(file=rec['path'],frames={p:q['n']for p,q in obs.items()})
    out=dict(branch=archives,catalog=catalog,columns='t_s x_m y_m z_m pitch_deg roll_sin_deg heading_deg transverse_angle_deg Fz_a_N Fz_b_N stress_MPa update_s L_gain L_shift L_hip R_gain R_shift R_hip'.split())
    (AS/'balance_list.js').write_text('window.APEX.control='+slim(out)+';','utf8')
    if not partial:
        folder=RES/'hip'
        table(folder/'lab.csv',data)
        summary=dict(streams=len(catalog),clips=len(data),frames=sum(r['frames']for r in data),poses=sum(r['poses']for r in data),
            bytes=sum(a['n_bytes']for a in files),max_abs=max(a['pos_error']for a in data))
        writej(folder/'lab.json',summary);refresh();print(summary)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true')
    build(p.parse_args().partial)
