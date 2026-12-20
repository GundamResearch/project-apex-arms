"""Reconstruct impulse from saved velocities using quaternion products, with no call into the diagnostic or solver."""
import sys,re,gzip,itertools,math
from pathlib import Path
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
def rotate(q,x,inv=False):
    a=q[...,:1];v=q[...,1:]*(-1 if inv else 1)
    return x+2*np.cross(v,a*x+np.cross(v,x))
def load_bodies(xml,names):
    root=ET.fromstring(xml);table={b.get('ID'):b for b in root.findall('BODY')}
    assert len(table)==len(names)==21 and set(table)==set(names)
    bodies=[table[x] for x in names]
    def read(b,k):return [float(v) for v in b.get(k).split() if v!='World']
    a=np.array([sum([read(b,k) for k in ('Position','Quaternion','LinearVelocity','AngularVelocity')],[]) for b in bodies])
    mass=np.array([float(b.get('Mass')) for b in bodies])
    sym=[0,3,4,3,1,5,4,5,2]
    inertia=np.array([read(b,'MOI') for b in bodies])[:,sym].reshape(-1,3,3)
    return a,mass,inertia
def calc(z,m,I):
    q=z[...,3:7]/np.linalg.norm(z[...,3:7],axis=-1,keepdims=True)
    P=z[...,7:10]*m[:,None]
    spin=rotate(q,np.einsum('nij,...nj->...ni',I,rotate(q,z[...,10:],True)))
    H=(np.cross(z[...,:3],P)+spin).sum(-2)
    E=.5*(np.sum(P*z[...,7:10],axis=(-2,-1))+np.sum(spin*z[...,10:],axis=(-2,-1)))
    C=np.average(z[...,:3],weights=m,axis=-2)
    return P.sum(-2),H,C,E
def source(k,c,g):
    stem=f'{k}_P00_{g}_local'
    if k.startswith(('Stan','NR30')):
        a=RES/'factorial/ode'/stem;b=RES/'feedback_cross/ode'/stem
    else:
        base=RES/('respace/validation' if k.startswith('RC') else 'trichannel/verification')
        a=base/'ode'/stem;b=base/'G19'/stem
    return a,a if c=='S4' else b
def tilt(q):
    q=q/np.linalg.norm(q,axis=-1,keepdims=True)
    axis=rotate(q[1:],rotate(q[0],np.array([0.,1.,0.]),True))
    return np.arctan2(np.linalg.norm(axis[:,::2],axis=1),axis[:,1])*180/np.pi
def maximum(v):return np.linalg.norm(v,axis=1).max()
def near(x,y,a=2.e-7):
    d=np.max(np.abs(x-y))
    assert d<a,(d,a)
    return d
def main():
    profile=readj(RES/'world/protocol.json')
    log=[];bypass=0
    for folder in ['world','couple','couple/bypass']:
        for mode in ['free','hinge']:
            for k,c,g in profile['schedule'][:4 if 'bypass' in folder else 32]:
                ident='_'.join([k,c,g]);s=RES/folder/mode/ident
                r=readj(s/'audit.json');a,b=source(k,c,g)
                xml=gzip.decompress((a/'configuration.xml.gz').read_bytes())
                bodies=ET.fromstring(xml)
                j=next(u for u in bodies.findall('JOINT') if u.get('ID')=='TrunkFloatingHinge')
                assert j.get('Body2ID')=='World' and j.get('Body1ID')=='Trunk'
                assert [float(v) for v in j.get('FloatingHingeAxis').split()]==[0.,1.,0.]
                if mode=='free':
                    alt=gzip.decompress((s/'configuration.xml.gz').read_bytes())
                    bodies.remove(j)
                    assert [x.attrib for x in bodies]==[x.attrib for x in ET.fromstring(alt)]
                    xml=alt;b=RES/'world/free'/ident
                assert r['xml']==hashlib.sha256(xml).hexdigest() and r['history']==sha(s/'impulses.npz')
                if folder=='couple':b=s
                if 'bypass' in folder:
                    bypass+=1
                    assert sha(s/'impulses.npz')==sha(RES/'world'/mode/ident/'impulses.npz')
                with np.load(b/'trace.npz') as h:
                    z=h['states'];names=list(h['bodies']);time=h['time']
                x,m,I=load_bodies(xml,names)
                tr=np.concatenate([x[None],z])
                P,H,C,E=calc(tr,m,I);n=len(time)
                assert r['frames']==n and abs(m.sum()-7206.495718438044)<1.e-6
                with np.load(s/'impulses.npz') as h:q=dict(h)
                ep=near(P,q['P']);eh=near(H,q['H']);ec=near(C,q['com'])
                angle=tilt(tr[:,names.index('Trunk'),3:7])
                et=near(angle,q['angle'],2.e-10);near(angle.max(),r['angle_max'])
                for v in (10,20,30):
                    ind=np.flatnonzero(angle>v)
                    assert (float(time[ind[0]]) if len(ind) else None)==r['tilt'+str(v)]
                raw=q['integrated'];aux=q['extra'];nt=q['steps']
                assert nt.sum()==r['steps'] and round(raw[:,23].sum())==r['points']
                near(time,np.cumsum(nt[:n])/1e4)
                nearest=P[0]+np.cumsum(raw[:n,:3],0);nearest[:,2]-=m.sum()*9.81*np.cumsum(nt[:n])/1e4
                residual=maximum(nearest-P[1:]);near(residual,r['P_max_Ns'],5.e-7)
                actual=q['sampled'].cumsum(0)+P[0]-P[1:]
                near(maximum(actual)/m.sum(),r['approx_dv'])
                inc=raw[:n,3:6].copy();inc[:,:2]+=raw[:n,6:8]
                for name,ix in [('missing_Nms',None),('H_max_Nms',3),('plus_muscle_Nms',9),('plus_pairs_Nms',15)]:
                    if ix:inc+=aux[:n,ix:ix+3]
                    near(maximum(H[0]+inc.cumsum(0)-H[1:]),r[name],2.e-6)
                near(aux[:,18].sum(),r['hinge_work_J'])
                near(raw[:,15].sum()/raw[:,14].sum(),r['outside'])
                near(.5*raw[:,8:10].sum()/m.sum()/r['D'],r['work_center'])
                near(q['forward'].sum()+q['back'].sum(),raw[:,0].sum())
                trms=math.sqrt(q['hinge_squares'].sum()*1e4/r['steps'])
                near(trms,r['hinge_rms_Nm'])
                # Non-overlapping 50 ms averages, skipping the one-step initial observation.
                h=aux[1:1+10*((n-1)//10),[3,5]].reshape(-1,10,2).sum(1)/.05
                rms50=np.sqrt(np.mean(np.sum(h*h,axis=1)))
                if mode=='free':
                    assert trms==0 and r['head_Ns']>0 and 'contact abort' in r['stop']
                if folder!='world':
                    per=readtab(s/'couples.csv');assert len(per)==78
                    assert sorted(int(u['type']) for u in per)==[0]*28+[1]*38+[2]*12
                    t=readtab(s/'wrench_summary.csv')[0]
                    near(sum(float(u['applied_J']) for u in per),float(t['correction_J']))
                    assert float(t['error_Nm'])<1e-5
                    if 'bypass' in folder:
                        near(np.array([[float(v[ax]) for ax in ('ix','iy','iz')] for v in per]).sum(0),aux[:,9:12].sum(0),1e-5)
                log.append(dict(study=folder,id=ident,mode=mode,frames=n,steps=r['steps'],angle_deg=et,dP=ep,dH=eh,dCOM=ec,linear=residual,rms50=rms50))
    assert len(log)==136 and bypass==8
    table(LOG/'world_checks.csv',log)
    out=dict(n=len(log),bypass=bypass,frames=sum(a['frames'] for a in log),steps=sum(a['steps'] for a in log),
       maxima={k:max(a[k] for a in log) for k in ['angle_deg','dP','dH','dCOM','linear']})
    writej(LOG/'world_checks.json',out);print(out)
if __name__=='__main__':main()
