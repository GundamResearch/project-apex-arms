"""Build paired release trajectories. World coordinates retained. The free side ends at the last sampled time."""
from lab_data import *
import multirate
from validation_data import refresh
import argparse
def one(task,study):
    k,control,g=task
    ident='_'.join(task)
    origin,standard=multirate.sources(k,control,g,'local')
    a=np.array(readj(origin/'meta.json')['a'])
    rig=rigdata(a)
    p=RES/study
    args=dict(key=k,control=control,law=g,source=study,ident=ident,a=a,rig=rig)
    blocks={}
    n=None
    for prefix,name in [('f','free'),('h','hinge')]:
        base=p/name/ident
        src=standard if name=='hinge' and study=='world' else base
        rec=readj(base/'audit.json')
        with np.load(src/'trace.npz') as z:
            if n is None:n=len(z['time'])
            assert len(z['time'])>=n
            st=z['states'][:n,[list(z['bodies']).index(b) for b in BODY]]
            pos=st[:,:,:7].copy()
            if prefix=='f':blocks['t']=z['time'][:n]
            else:assert np.array_equal(blocks['t'],z['time'][:n])
            # Float32 in the world frame, no registration or retiming.
            blocks[prefix+'pose']=pos.astype('f4')
            blocks[prefix+'Fz']=z['grf'][:n,[2,7]].astype('f4')
            assert np.max(abs(pos-blocks[prefix+'pose']))<1.e-6
        with np.load(base/'impulses.npz') as w:
            assert n<=len(w['angle'])
            blocks[prefix+'angle']=w['angle'][:n]
            blocks[prefix+'C']=w['com'][1:1+n]
            for j,i in enumerate([3,9]):
                blocks[prefix+'j'+str(j)]=w['extra'][:n,i:i+3]
            blocks[prefix+'tau']=np.sqrt(w['hinge_squares'][:n]*1.e4/w['steps'][:n])
            rms50=w['extra'][1:1+10*((rec['frames']-1)//10),[3,5]].reshape(-1,10,2).sum(1)/.05
            rec['rms50']=np.sqrt(np.mean(np.sum(rms50*rms50,axis=1)))
        args[prefix]=rec
    if study=='world':
        with np.load(RES/'footprint/trials'/ident/'limits.npz') as z:
            for ms in (5,25,50,100):
                q='w%d_'%ms;A=z[q+'bound'];xy=z[q+'xy']
                blocks[q+'i']=z[q+'index'].astype('u2')
                blocks[q+'y']=np.column_stack([-A[:,24],A[:,8],xy[:,:,1]]).astype('f4')
                blocks[q+'gap']=z[q+'gap'].astype('f4')
                blocks[q+'normal']=z[q+'normal'].astype('f4')
    args['n']=n
    name='release_'+study+'_'+ident.replace('-','_')
    data=pack(name,blocks,args)
    return dict(**data,study=study,id=ident,frames=n,samples=n*2*21)
def main(preview):
    tasks=readj(RES/'world/protocol.json')['schedule']
    if preview:tasks=tasks[:4]
    rows=[one(task,s) for task in tasks for s in ['world','couple']]
    if not preview:
        table(RES/'world/lab.csv',rows)
        out=dict(pairs=len(rows),bodies=21,frames=sum(a['frames']*2 for a in rows),samples=sum(a['samples'] for a in rows),bytes=sum(a['n_bytes'] for a in rows))
        assert out['pairs']==64
        writej(RES/'world/lab.json',out);refresh();print(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true')
    main(p.parse_args().preview)
