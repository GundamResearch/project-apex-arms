"""PROJECT APEX. Mass-conserving affine body map on a published skeleton.
x = ln(M / M0), h = log transverse head scale, z = distal leg residual.
The 25 reference regions are the static assembly. No active gait is inferred.
"""
from io_apex import get,RAW
import numpy as np
from dataclasses import dataclass
from functools import lru_cache
REF=get(RAW/'reference_body.json')
REG=REF['parts']
BASE=np.array([p['mass'] for p in REG])
P0=np.array([p['pos'] for p in REG])
V0=np.array([p['C'] for p in REG])
TAG=[p['name'] for p in REG]
INDEX={v:k for k,v in enumerate(TAG)}
JOINT={k:np.array(v) for k,v in REF['pivots'].items()}
M0=float(BASE.sum())
I0=float(REF['whole_I'][2][2])
C0=np.array(REF['COM'])
H0=float(REF['hip_origin'][2])
F0=2*sum([52012.8,25838.1,122425.8,65075.4,128885.4,68075.2,23149.5,327642.])/67
DISTAL=-0.0498273418794291
def seg(s,n):return JOINT[s+n+'Joint']
def len0(s,a,b):return np.linalg.norm(seg(s,a)-seg(s,b))
D0=(len0('Right','Knee','Ankle')+len0('Right','Ankle','MTP'))/len0('Right','Hip','Knee')
def shell(x,h,z,*,distal=DISTAL,tail=0.,balance=1.,head_budget=1.,details=False):
    """Return whole-body tensors or reduced performance. Arrays flatten in C order.
    Tail parameter changes length at constant tail volume. balance=1 spreads 
    cranial allocation across remaining regions, 0 takes only from torso.
    """
    x,h,z,tail=[v.ravel() for v in np.broadcast_arrays(x,h,z,tail)]
    n=x.size
    r=np.exp(x);s=r**(1/3);t=np.exp(h);d=np.exp(z+distal*x);tl=np.exp(tail)
    # Head and neck depth/width. Head mass is proportional to width times depth.
    # No multiplication by body scale here. s applied once at output.
    mh=t**(2*head_budget);mn=t**head_budget
    loss=(mh-1)*(BASE[0]+BASE[1])+(mn-1)*BASE[2]
    w=1-balance*loss/BASE[3:].sum()
    wb=w-(1-balance)*loss/BASE[3]
    if np.min(wb)<=0 or np.min(w)<=0:raise ValueError('cranial budget')
    # Preserve volume by equal transverse scaling, including new distal length.
    unit=np.ones(n)
    def transform(axial,normal,u):
        return np.einsum('i,jk->ijk',normal,np.eye(3))+np.einsum('i,j,k->ijk',axial-normal,u,u)
    def at(T,p):return np.einsum('nij,nj->ni',T,np.broadcast_to(p,(n,3)))
    long=np.array([1.,0.,0.])
    eye=np.eye(3)
    A=np.zeros((n,25,3,3))
    ctr=np.empty((n,25,3)); wt=np.empty((n,25))
    def setreg(i,T,wt0,pivot,delta=0.):
        A[:,i]=T
        ctr[:,i]=pivot+at(T,P0[i]-pivot)+delta
        wt[:,i]=wt0*BASE[i]
    head_axis=np.array([3.74,0.,.05])
    for i in [0,1]:setreg(i,transform(unit,np.sqrt(mh),long),mh,head_axis)
    setreg(2,transform(unit,np.sqrt(mn),long),mn,np.zeros(3))
    setreg(3,transform(unit,np.sqrt(wb),long),wb,np.zeros(3))
    setreg(4,transform(tl,np.sqrt(w/tl),long),w,np.array([-0.58,0.,0.]))
    # Anchors translate with the stretched chain. Attachment breadth stays fixed.
    hips=[];feet=[]
    for side in ('Right','Left'):
        hip,kne,ank,mtp=[seg(side,j) for j in ('Hip','Knee','Ankle','MTP')]
        hips.append(hip)
        for section,start,end,factor,shift in [
            ('Thigh',hip,kne,unit,0.),
            ('Shank',kne,ank,d,0.),
            ('Tarsus',ank,mtp,d,(d-1)[:,None]*(ank-kne))]:
            axis=(end-start)/np.linalg.norm(end-start)
            mat=transform(factor,np.sqrt(w/factor),axis)
            for suffix in ['Prox','Dist']:
                setreg(INDEX[side+section+suffix],mat,w,start,shift)
        delta=(d-1)[:,None]*(mtp-kne)
        feet.append(mtp+delta)
        setreg(INDEX[side+'PesDigits'],transform(unit,np.sqrt(w),long),w,mtp,delta)
        for key in ('Arm','Forearm','Hand'):
            i=INDEX[side+key]
            setreg(i,transform(unit,np.sqrt(w),long),w,P0[i])
    A*=s[:,None,None,None]
    ctr*=s[:,None,None]
    wt*=r[:,None]
    V=A@V0@A.swapaxes(-1,-2)
    mass=wt.sum(1)
    cm=np.einsum('ij,ijk->ik',wt,ctr)/mass[:,None]
    R=ctr-cm[:,None,:]
    W=V+R[:,:,:,None]*R[:,:,None,:]
    second=np.einsum('ij,ijkl->ikl',wt,W)
    inertia=np.trace(second,axis1=1,axis2=2)[:,None,None]*eye-second
    legI=np.zeros(n)
    for si,side in enumerate(('Right','Left')):
        ix=[i for i,q in enumerate(TAG) if q.startswith(side) and any(j in q for j in ['Thigh','Shank','Tarsus','PesDigits'])]
        dl=ctr[:,ix,:]-s[:,None,None]*hips[si]
        legI+=np.sum(wt[:,ix]*(dl[:,:,0]**2+dl[:,:,2]**2+V[:,ix,0,0]+V[:,ix,2,2]),axis=1)
    if details:
        return dict(mass=mass,cm=cm,inertia=inertia,legI=legI,wt=wt,ctr=ctr,V=V,A=A,feet=np.stack(feet,1)*s[:,None,None],w=w,d=d)
    L=H0-(d-1)*(seg('Right','MTP')-seg('Right','Knee'))[2]
    hip=s*L
    I=inertia[:,2,2]
    # Hip muscle volume / fascicle length times lever length, all relative.
    torque=r*w
    hip_ratio=hip/H0
    yaw=torque*I0/I
    acc=w/hip_ratio
    swing=legI/base_swing()/r/hip_ratio**2
    support=(cm[:,0]/C0[0])/w
    # Homologous mean beam with unchanged outer/inner diameter ratio. Unit scaling:
    # section modulus ~ (s sqrt(w/d))^3, bending moment ~ s^4 d.
    bending=s*d**2.5/w**1.5
    cot=90.284*(100*hip)**(-.77)
    out=dict(kg=mass,head_kg=wt[:,0]+wt[:,1],width_m=.772*s*np.sqrt(mh),distal_ratio=D0*d,
        length_m=s*(REF['total_length']+(-.58-REF['tail_x'])*(tl-1)),hip_m=hip,cm_x_m=cm[:,0],cm_z_m=cm[:,2],
        yaw_kgm2=I,swing_kgm2=legI,pitch_kgm2=inertia[:,1,1],roll_kgm2=inertia[:,0,0],bite_N=F0*s**2*mh,
        cot_J_kg_m=cot,turn_rel=yaw,acc_rel=acc,swing_rel=swing,support_rel=support,bend_rel=bending,allocation=w)
    return out
@lru_cache(maxsize=1)
def base_swing():
    return float(shell(0.,0.,0.,details=True)['legI'][0])
def metrics(x,h,z,chunk=4096,**opts):
    x,h,z,t=[q.ravel() for q in np.broadcast_arrays(x,h,z,opts.pop('tail',0.))]
    out={}
    for i in range(0,len(x),chunk):
        a=slice(i,i+chunk)
        for k,v in shell(x[a],h[a],z[a],tail=t[a],**opts).items():out.setdefault(k,[]).append(v)
    return {k:np.concatenate(v) for k,v in out.items()}
if __name__=='__main__':
    print(M0,F0,H0,D0,REF['tail_x'])
    print({k:np.round(v,3).tolist() for k,v in metrics([0.,.55,-.72,0.],[0.,0.,0.,.2],[0.,0.,0.,.05]).items()})