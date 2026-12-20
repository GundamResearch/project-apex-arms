"""Build the evidence arrays for the editable section comparison and film."""
from web32 import *
import os
from time29 import fmt29,vm_from_stress
P=Path(os.environ['APEX_SOLID_MODEL'])
def model():
    for child in ['source','checks','glb','preview']:(P/child).mkdir(parents=True,exist_ok=True)
    # Single, common S15 action. Anchor on F27 in the recorded comparison of study 31.
    rows=csvin('35_31_peaks.csv')
    r=next(q for q in rows if q['source']=='S15'and q['body']=='F27'and q['case']=='P01'and q['law']=='disk'and q['shaft']=='5'and q['alpha']=='1.0')
    step=int(r['step'])
    meta,names,states,W=rawcase(31,'S15','disk')
    w=W[step-1,3]
    assert max(abs(w-np.array([float(r[k])for k in ['F','Mx','My','T','Vx','Vy']])))<1.e-8
    record={'study':31,'trial':meta['trial'],'source':meta['load_sha'],'step':step,'time_s':step*50.e-6,'shaft':5,
            'wrench':w.tolist(),'wrench_order_units':['F N','Mx Nm','My Nm','T Nm','Vx N','Vy N'],
            'body':'right thigh','display_depth_mm':142.,'fields':[]}
    data={'F':w,'time':np.array([step*50.e-6])}
    for b in ('F27','X31'):
        a=fields(b,5,sub=4)[0];data[b+'_xy']=a[:,:,:2]
        z,H=fmt29(b,5,'d')
        T=a[:,:,2:].reshape(-1,6,6)
        for mode in ('off','on'):
            load=w.copy()
            if mode=='off':load[4:]=0
            h=vm_from_stress(T@load).reshape(a.shape[:2])
            exact=vm_from_stress(H@load);i=int(np.argmax(exact))
            data[b+'_'+mode]=h
            record['fields'].append(dict(id=b+'_'+mode,MPa=float(exact[i]),display=float(h.max()),
               x_mm=z[i].real,y_mm=z[i].imag,mesh_grid='d',shape=list(h.shape)))
    np.savez_compressed(P/'source/fields.npz',**data)
    record['sha']=sha(P/'source/fields.npz')
    (P/'source/evidence.json').write_text(json.dumps(record,indent=2),'utf8')
    csvout('37_slice.csv',record['fields'])
    print(record)
if __name__=='__main__':model()
