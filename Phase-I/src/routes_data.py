"""Playback bundles for path clearance, keyed by trace. No motion is generated client side."""
from lab_data import *
import path_audit as pa
from xml.etree import ElementTree as ET
def maskobj(j):
    mask,d,c=pa.board(j)
    return dict(d=d,ctr=c,rows=[''.join(str(int(v)) for v in r) for r in mask])
EXTRA=RES/'extra_paths'
def extra_streams():
    pool={}
    table_map={}
    for ref,subj,ctrl in [('assembly','SCC-H0','S4'),('assembly','SCC-X1','S4'),
                          ('medulla/mid','MD3-H0','G19'),('medulla/mid','MD5-C2','S4'),
                          ('trichannel/verification','MD3TC5-H0','S4'),
                          ('trichannel/verification','MD3TC5-H0','G19'),
                          ('trichannel/verification','MD5TC2-C2','S4'),
                          ('respace/validation','RC3B-H0','S4')]:
        base=RES/ref
        for g in ['box','disk']:
            sub=subj+'_P00_'+g+'_local'
            cfg=base/'ode'/sub
            traj=base/('ode' if ctrl=='S4' else 'G19')/sub
            if not (traj/'trace.npz').is_file():raise FileNotFoundError(traj)
            if len(np.load(traj/'trace.npz')['time'])!=2001:continue
            name=subj+'_'+g+'085_'+ctrl
            pool[name]=(cfg,traj)
            key=f'{subj}_P00_{g}_{ctrl}'
            table_map[name]=[dict(r,animal=name) for r in readtab(base/'shafts.csv') if r['animal']==key]
            assert len(table_map[name])==6
    return pool,[q for v in table_map.values() for q in v]
def main():
    pool=pa.catalog()
    docs={};raw=pa.OUT;sn=readtab(raw/'shafts.csv')
    cols=['f','p','x','y','d','ref','n','h','solid']
    tags=[k for k in pool if k in registry()[0] or k.startswith('Stan_') or k.startswith('NR30_') or ('Q00' in k and k.startswith('NR30-'))]
    assert len(tags)==14,tags
    extra,more=extra_streams()
    assert not set(extra).intersection(tags)
    EXTRA.mkdir(exist_ok=True)
    sn+=more;pool.update(extra);tags+=list(extra)
    ref=[maskobj(GS.find("JOINT[@ID='"+n+"']")) for n in pa.bones]
    payload=0
    for key in tags:
        src,f=pool[key]
        m=readj(src/'meta.json');a=np.array(m['a']);layout=ET.fromstring(gzip.decompress((src/'configuration.xml.gz').read_bytes()))
        z=np.load(f/'trace.npz');t=z['time'];nr=len(t)
        meta=readj(f/'meta.json');refsource=meta.get('summary',meta)
        assert nr==2001
        folder=EXTRA if key in extra else raw
        fp=folder/(key+'_paths.npz')
        if not fp.is_file():
            pa.OUT=folder
            try:p,b,j,h=pa.audit(key,pool[key],48,True)
            finally:pa.OUT=raw
            for r in b:
                old=next(v for v in sn if v['animal']==key and v['shaft']==r['shaft'])
                for col in ['deep_frames','new_frames','new_persistent_frames']:assert r[col]==int(old[col])
        routes=np.load(fp);points=routes['relative']
        # Two difference passes reduce the repeated cost of moving sampled lines.
        assert points.shape==(501,78,18,3)
        delta=points.copy()
        delta[:,:,1:]-=points[:,:,:-1]
        delta[1:]-=delta[:-1].copy()
        back=np.cumsum(np.cumsum(delta,axis=0,dtype='i2'),axis=2,dtype='i2')
        assert np.array_equal(points,back)
        nodes=list(routes['names'])
        cloud=np.load(folder/(key+'_crossings.npz'))['data']
        cloud=cloud[(cloud[:,10]==1)&(abs(cloud[:,3:5]).max(1)<.235)]
        x=cloud
        assert len(nodes)==78
        index=np.lexsort((x[:,7],x[:,1],x[:,0],x[:,2]))
        x=x[index]
        spots=np.c_[x[:,0:2],np.rint(x[:,[3,4,7,8]]*100000),x[:,11:13],x[:,9]]
        assert abs(spots).max()<32767
        offsets=np.cumsum(np.r_[0,np.bincount(x[:,2].astype(int)*nr+x[:,0].astype(int),minlength=6*nr)]).astype('u4')
        assert offsets[-1]==len(x)
        state=z['states'][:,[list(z['bodies']).index(v) for v in BODY]]
        body=state[:,:,:7].copy();body[:,:,0]-=body[:,:1,0].copy()
        q=body[:,:,3:7];sign=(q[:-1]*q[1:]).sum(-1)<0
        q[1:]*=np.cumprod(np.where(sign,-1.,1.),axis=0)[:,:,None]
        sc=np.array([2500.]*3+[32767.]*4);packed=np.rint(body*sc);assert abs(packed).max()<=32767
        idx=[list(z['shafts']).index(k) for k in pa.bones]
        blocks=dict(muscle=delta,body=packed.astype('i2'),t=t.astype('f4'),anchors=spots.astype('i2'),start=offsets,sig=z['stress'][:,idx].astype('f4'))
        blocks['lost']=((x[:,8]>0)&(x[:,7]<0)).astype('u1')
        blocks['older']=((x[:,8]<=0)&(x[:,8]-x[:,7]>.005)).astype('u1')
        label=key.split('_')[0].replace('-H0','')
        title=(label+'　'+('圆盘' if 'disk' in key else '原接触')+('  0.85' if '085' in key else '  1.00')+('  G19' if 'G19' in key else ''))
        rec=[next(r for r in sn if r['animal']==key and r['shaft']==n) for n in pa.bones]
        shaft=[maskobj(layout.find("JOINT[@ID='"+n+"']")) for n in pa.bones]
        rig=rigdata(a);profile=dict(a=a,rig=rig,area=evaluate(a,detail=True)['area'])
        info=dict(labels=nodes,step=2400,profile=profile,board=shaft,summary=rec,columns=cols,src=f.relative_to(ROOT).as_posix())
        token='routes_'+key.replace('-','_')
        recp=pack(token,blocks,info);payload+=recp['n_bytes']
        docs[key]=dict(title=title,file=token,t=nr,src=info['src'],local_peak=refsource['peak_MPa'],hits=len(x),id=label,archive=folder.relative_to(ROOT).as_posix())
    (AS/'routes_list.js').write_text('window.APEX.straps='+slim(dict(profiles=docs,original=ref))+';','utf8')
    records=[dict(path=v.name,bytes=v.stat().st_size,sha256=sha(v)) for v in sorted(AS.glob('*.js'))]
    spec=readj(RES/'lab_data.json')
    spec.update(files=records,payload=sum(r['bytes'] for r in records),muscle_streams=docs,streams_bytes=payload)
    writej(RES/'lab_data.json',spec)
    print('trajectories',len(docs),'labelled anchors',sum(r['hits'] for r in docs.values()),'extra MiB',payload/2**20)
if __name__=='__main__':main()
