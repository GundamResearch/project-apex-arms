"""Inertia-matched ellipsoid rig and independently checked individual phenotypes.
A uniform solid ellipsoid built from L with LL^T = 5 C has covariance C.
The individual mass is independent of the volume depicted by this moment model.
"""
from gallery_planet import WEB,save_js,LIB,DATA
from descent import *
from math import pi
import anatomy as ax
from scipy.special import expit
import numpy as np
CARD_FIELDS=['kg','length_m','hip_m','bite_N','cm_x','cm_y','cm_z','yaw','pitch','roll','muscle','arm_kg',
   'chord_mm','upper_mm','fore_mm','hand_mm','arc_deg','shift_mm','tilt_deg','span_factor','arm_power','coat',
   'gain','retention','social','scavenge','arm_number','hind_scale','inv_w','tail_fraction','fmr_MJ','skull_scale']
def ellipsoid_kit():
    segments=[];arms=[]
    group=np.full(25,-1,dtype='i4')
    for j,ids in enumerate(ax.GROUPS):group[ids]=j
    for i,k in enumerate(ax.TAG):
        j=int(group[i]);side='Right' if k.startswith('Right') else 'Left'
        anchor,u=ax.direction(j,i);scale=0
        move=np.zeros(3)
        if j==0:
            move[0]=ax.SPAN
            scale=1
        if (j==6 and 'Tarsus' in k) or j==7:
            move=ax.seg(side,'Ankle' if j==6 else 'MTP')-ax.seg(side,'Knee')
            scale=6
        d=np.linalg.cholesky(5.*ax.V0[i])
        if j==4:
            m=(i-12)%10
            u=pb.geom()[m+1].copy()*[1.,1. if i<22 else -1.,1.]
            u=u/np.linalg.norm(u)
            if i>=22:d=np.linalg.cholesky(5.*ax.V0[12+m]*np.outer([1.,-1.,1.],[1.,-1.,1.]))
        segments.append(dict(name=k,kind=j,anchor=anchor.tolist(),direction=u.tolist(),
             pose=ax.P0[i].tolist(),base=ax.BASE[i],movement=move.tolist(),multiplier=scale,
             generator=d.tolist()))
    for i,p,h,b in pb.types():
        ctr=pb.forward(b,np.zeros(3))[-1][0]
        arms.append(dict(percent=p,shift=h,L=b.L,lengths=b.lengths.tolist(),position=ctr.tolist(),
                   area=(ax.BASE[12:15]@b.lengths)/pb.BASEM))
        assert len(arms)==i+1
    return dict(parts=segments,arms=arms,tags=ax.TAG,joint='fitted 18 mm elbow spacer',
      fields=CARD_FIELDS,scales=list(pb.PERCENT),reference_mass=ax.M0,reference_span=pb.P+pb.Q+pb.R,
      source='BHI 3033 reconstruction and declared PROJECT APEX assumptions. A uniform ellipsoid matches covariance only.')
def frame(g,checker=None,details=False):
    g=np.asarray(g,float)
    assert g.ndim==2 and g.shape[1]==28
    pct=np.clip(np.floor(.5+(np.exp(g[:,3])-1.)*28.47233328475241).astype('i4')+2,0,10)
    move=np.clip(np.floor(.5+g[:,26]/10.).astype('i4')+7,0,14)
    tilt=np.clip(np.floor(.5+g[:,27]/4.).astype('i4')+5,0,10)
    idx=pct*15+move
    code=idx+tilt*165
    m=np.array([pb.build_parcel(i,0).L for i in pb.PERCENT])[pct]
    genes=g[:,:25].copy()
    genes[:,3]=np.log(m)
    s=ax.tensor(genes,True)
    wt=s['wt'];xyz=s['ctr'];cov=s['V']
    lens=np.empty((len(g),3))
    for i,p,d,b in pb.types():
        sel=np.flatnonzero(idx==i)
        if not len(sel):continue
        L=b.lengths;ref=pb.forward(b,np.zeros(3))[-1][0]
        raw=ax.BASE[12:15]*L
        a=wt[sel,12:15].sum(1)
        lens[sel]=L*[pb.P,pb.Q,pb.R]
        for j in range(3):
            u=pb.geom()[1+j];u=u/np.linalg.norm(u)
            w=a*raw[j]/raw.sum()
            r=np.sqrt(w/(s['r'][sel]*raw[j]))
            A=np.outer(u,u)
            S=A*L[j]+r[:,None,None]*(np.eye(3)-A)
            V=(S@ax.V0[12+j]@S.transpose(0,2,1))*s['s'][sel,None,None]**2
            for k,y in [(12+j,1.),(22+j,-1.)]:
                sy=np.array([1.,y,1.])
                xyz[sel,k]=s['s'][sel,None]*ref[j]*sy
                cov[sel,k]=V*sy[:,None]*sy[None,:]
                wt[sel,k]=w
    mass=wt.sum(1)
    centre=np.einsum('ij,ijk->ik',wt,xyz)/mass[:,None]
    step=xyz-centre[:,None,:]
    second=cov+step[:,:,:,None]*step[:,:,None,:]
    M=np.einsum('ij,ijkl->ikl',wt,second)
    I=M.trace(axis1=1,axis2=2)[:,None,None]*np.eye(3)-M
    arm_mass=wt[:,ax.GROUPS[4]].sum(1)
    chord=lens*s['s'][:,None]
    tab=np.column_stack([mass,s['length'],s['hip'],s['bite'],centre,I[:,2,2],I[:,1,1],I[:,0,0],s['muscle'],arm_mass,
        chord.sum(1),chord,40.*np.exp(g[:,5]),(move-7)*10.,(tilt-5)*4.,m,np.exp(g[:,4]),
        expit(g[:,15]),g[:,19],g[:,20],g[:,24],g[:,25],idx,s['d'],s['w'],s['tail_fraction'],ax.fmr(mass),np.exp(g[:,1])])
    assert tab.shape==(len(g),len(CARD_FIELDS)) and np.isfinite(tab).all()
    err=0.
    if checker is not None:
        c=np.tile(DEFAULTS,(len(g),1));z=np.zeros((len(g),2),'i4')
        compiled=checker.probe(g,c,z)
        physical=np.c_[mass,centre,I[:,2,2],I[:,1,1],I[:,0,0],m,arm_mass/s['r']/2.,s['w'],code]
        np.testing.assert_allclose(physical,compiled[:,:11],rtol=1.e-10,atol=1.e-10)
        np.testing.assert_array_equal(idx,compiled[:,10]%165)
        err=float(np.max(abs(physical-compiled[:,:11])/np.maximum(1.,abs(physical))))
    if details:return tab,s['mult'],err,s|dict(I=I,cm=centre,wt=wt,ctr=xyz,V=cov)
    return tab,s['mult'],err
def anchor_case():
    ref=np.r_[G0,0.,0.]
    x=Interference(False)
    card,mult,err,b=frame(ref[None],x,True)
    axes=np.linalg.cholesky(5*b['V'][0])
    return dict(genes=ref.tolist(),card=card[0].tolist(),massScale=mult[0].tolist()),dict(err=err,centres=b['ctr'][0].tolist(),
        components=b['wt'][0].tolist(),generators=axes.tolist())
def make_body():
    ref,checks=anchor_case()
    data=ellipsoid_kit()|dict(reference=ref,keys=GENE_NAMES)
    manifest=save_js(WEB/'rig.js','APX_RIG',data)
    put(LIB/'Source/moments.json',data)
    put(LIB/'Validation/moments.json',dict(web=manifest,benchmark=checks))
    print(manifest,dict(zip(CARD_FIELDS,ref['card'])),flush=True)
if __name__=='__main__':make_body()
