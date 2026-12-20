"""Affine, mass-conserving 25-part morphology and retargeting to the 21-body ODE topology."""
from model import *
from scipy.spatial.transform import Rotation
from copy import deepcopy
import subprocess,itertools
from reference import tensor2cov, cov2tensor, aggregate, moments
BODY=[b.get('ID') for b in GS.findall('BODY')]
PARTS=ref['parts']
ID={n:i for i,n in enumerate(BODY)}
STATIC=np.stack([-nvec(b.get('Offset'))-np.array(ref['hip_origin']) for b in GS.findall('BODY')])
H0=np.array(ref['hip_origin'])
MASS=np.array([float(b.get('Mass')) for b in GS.findall('BODY')])
IREF=np.stack([moments(b) for b in GS.findall('BODY')])
def symmetry(pos,side):
    return pos*np.array([1.,side,1.])
def xyz(s):return np.array(s.split()[1:],float)
def matq(s):return Rotation.from_quat(xyz(s),scalar_first=True).as_matrix()
def p_to_I(C):return np.eye(3)*np.trace(C,axis1=-2,axis2=-1)[...,None,None]-C
def to_mom(a):
    return np.stack([a[...,0,0],a[...,1,1],a[...,2,2],a[...,0,1],a[...,0,2],a[...,1,2]],axis=-1)
def collect(a,detail=None):
    """Vectorized in cases, with parameter axis first. Returns kg, bind pose centres, full inertia
    tensors and local joint offsets. Treat one side per leg in the algebra, both sides here."""
    a=np.atleast_2d(a)
    if a.shape[0]!=N:a=a.T
    n=a.shape[1];s=a[0]
    gg=geom(a) if detail is None else detail
    Pn=np.zeros((n,25,3));Mi=np.zeros((n,25));Ci=np.zeros((n,25,3,3));Qn=np.zeros((n,9,3,3))
    for gi,G in enumerate(gg['groups']):
        x,y,z,xx,xz,zz,wy=G
        A=Qn[:,gi];A[:,0,0]=s*xx;A[:,2,0]=A[:,0,2]=s*xz;A[:,2,2]=s*zz;A[:,1,1]=s*wy
    for i,item in enumerate(PARTS):
        gi=group(item['name'])
        side=-1 if item['name'].startswith('Right') else 1
        A=Qn[:,gi]
        x,y,z=gg['groups'][gi][:3]
        mu=symmetry(R[gi][1],side)
        Pn[:,i,:]=np.stack((x*s,y*s*side,z*s),1)+A@(np.array(item['pos'])-mu)
        Ci[:,i]=A@np.array(item['C'])@A.transpose(0,2,1)
        Mi[:,i]=float(item['mass'])*s**3*gg['group_ratio'][gi]
    # GaitSym pools the five axial parts in a single body. Preserve all components.
    m=Mi[:,:5];mass=m.sum(1)
    trunk=np.einsum('ij,ijk->ik',m,Pn[:,:5])/mass[:,None]
    d=Pn[:,:5]-trunk[:,None,:]
    I=p_to_I(Ci)*Mi[:,:,None,None]
    II=I[:,4:].copy();MM=Mi[:,4:].copy();PP=Pn[:,4:].copy()
    PP[:,0]=trunk;MM[:,0]=mass
    II[:,0]=I[:,:5].sum(1)+p_to_I(np.einsum('ni,nij,nik->njk',m,d,d))
    cm=np.einsum('ni,nij->nj',MM,PP)/MM.sum(1)[:,None]
    dc=PP-cm[:,None]
    Ifull=II.sum(1)+p_to_I(np.einsum('ni,nij,nik->njk',MM,dc,dc))
    hip=gg['wy'][2]*s
    piv={}
    for side in ('Right','Left'):
        sign=1 if side=='Right' else -1
        p=PIV['Hip'][None]*hip[:,None]
        p[:,1]*=sign
        piv[side+'HipJoint']=p
        for ji,jj,L in [('Hip','Knee',a[8]),('Knee','Ankle',a[9]),('Ankle','MTP',a[10])]:
            p=p+(PIV[jj]-PIV[ji])[None]*(s*L)[:,None]
            p[:,1]=PIV[jj][1]*hip*sign
            piv[side+jj+'Joint']=p
        sh=np.stack((PIV['Shoulder'][0]*a[4]*s,PIV['Shoulder'][1]*sign*hip,PIV['Shoulder'][2]*gg['dz'][2]*s),1)
        for name in ['Shoulder','Elbow','Wrist']:
            piv[side+name+'Joint']=sh+(PIV[name]-PIV['Shoulder'])[None]*np.array([1.,sign,1.])*(s*a[7])[:,None]
    # Offsets from each parent COM to its joint, and from child COM to that same joint.
    # For a fixed joint use child centre as the reference point.
    new=np.zeros((n,21,2,3));old=np.zeros((21,2,3));parents=[-1]*21
    old[0,1]=-STATIC[0];new[:,0,1]=-PP[:,0]
    for j in GS.findall('JOINT'):
        par,child=j.get('Body1ID'),j.get('Body2ID')
        if child=='World':continue
        pi,ci=ID[par],ID[child];parents[ci]=pi
        if j.get('Type')=='Hinge':
            old[ci,0]=xyz(j.get('HingeAnchor'))
            old[ci,1]=xyz(j.get('Body2HingeAnchor'))
            new[:,ci,0]=piv[j.get('ID')]-PP[:,pi]
            new[:,ci,1]=piv[j.get('ID')]-PP[:,ci]
        else:
            old[ci,0]=STATIC[ci]-STATIC[pi]
            new[:,ci,0]=PP[:,ci]-PP[:,pi]
    assert all(p in (0,i-1) for i,p in enumerate(parents) if i)
    # Keep XML precision (including sub-millimetre stop/anchor serialization discrepancies).
    for j in GS.findall("JOINT[@Type='Hinge']"):
        pi,ci=ID[j.get('Body1ID')],ID[j.get('Body2ID')]
        basep=np.array(ref['pivots'][j.get('ID')])
        for slot,k in enumerate([pi,ci]):
            new[:,ci,slot]+=(old[ci,slot]-(basep-STATIC[k]))[None,:]*s[:,None]
    return dict(M=MM,P=PP,I=II,cm=cm,full_I=Ifull,Ag=Qn,new=new,old=old,parents=parents,part_pos=Pn,part_mass=Mi,part_C=Ci,pivots=piv)
def scalar_rig(a):
    sc=collect(a)
    out={k:(v if k in ['old','parents','pivots'] else v[0]) for k,v in sc.items()}
    out['pivots']={k:v[0] for k,v in sc['pivots'].items()}
    return out
def reference_state(k='4'):
    x=ET.parse(raw_gait(k))
    bodies=x.findall('BODY')
    Rw=np.array([matq(i.get('Quaternion')) for i in bodies])
    P=np.array([xyz(i.get('Position')) for i in bodies])
    V=np.array([nvec(i.get('LinearVelocity')) for i in bodies])
    omg=np.array([nvec(i.get('AngularVelocity')) for i in bodies])
    return x,Rw,P,V,omg
def retarget(Rw,P,V,omg, L, dtime, rig):
    """Length and clock similarity plus recursive offset corrections.
    The residual joint mismatch in the original ODE state is kept, scaled with length."""
    new,old=rig['new'],rig['old'];parent=rig['parents']
    d=new-L*old
    dp=np.zeros_like(P);dv=np.zeros_like(V)
    for child in range(21):
        par=parent[child]
        b=Rw[...,child,:,:]@d[child,1]
        if par>=0:
            a=Rw[...,par,:,:]@d[child,0]
            dp[...,child,:]=dp[...,par,:]+a
            dv[...,child,:]=dv[...,par,:]+np.cross(omg[...,par,:],a)
        dp[...,child,:]-=b
        dv[...,child,:]-=np.cross(omg[...,child,:],b)
    return P*L+dp,(V*L+dv)/dtime,omg/dtime
def verify():
    base=scalar_rig(X0)
    print('mass pos tensor joint residuals',*[abs(a-b).max() for a,b in [(base['M'],MASS),(base['P'],STATIC),(base['I'],IREF),(base['new'],base['old'])]])
    p=np.load(RES/'qualified/pool.npz')
    maxima={}
    for q in np.array_split(p['A'].astype('f8'),24,axis=1):
        a=evaluate(q,detail=True);rig=collect(q,a['shape'])
        for k,m,n in [('M',rig['M'].sum(1),a['mass']),('yaw',rig['full_I'][:,2,2],a['yaw']),('cx',rig['cm'][:,0],a['cx']),('cy',rig['cm'][:,1],a['shape']['cy']),('cz',rig['cm'][:,2],a['shape']['cz'])]:
            maxima[k]=max(maxima.get(k,0.),float(abs(m-n).max()))
        for name,budget in [('muscle_ratio',U),('bone_ratio',K)]:
            rel=np.stack(a['shape'][name])
            maxima[name]=max(maxima.get(name,0.),float(abs(budget@rel-budget.sum()).max()))
        assert np.linalg.eigvalsh(rig['I']).min()>0
    print('maximum difference',maxima)
    writej(RES/'mass_checks.json',maxima)
    assert max(maxima.values())<1e-5
if __name__=='__main__':verify()