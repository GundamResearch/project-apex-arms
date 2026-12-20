"""Analytic log-mass tangent at x=h=z=0 to the full 25-region body map.
Reference tail length can vary by world. All masses scale in common at h=0.
"""
import numpy as np
import mechanics as body
def shape_tangent(w):
    b=body.shell(0.,0.,0.,tail=w.tail,distal=w.distal,balance=w.balance,details=True)
    d=w.distal
    cc=b['ctr'][0];mass=b['wt'][0];second=b['V'][0]
    du=np.zeros_like(cc);dv=np.zeros_like(second)
    stride=(body.seg('Right','MTP')-body.seg('Right','Knee'))[2]
    leg=-d*stride/body.H0
    swing0=0.;swings=0.
    for side in ('Right','Left'):
        hip,knee,ank,fore=[body.seg(side,r) for r in ('Hip','Knee','Ankle','MTP')]
        for part,start,end,extra in [('Shank',knee,ank,np.zeros(3)),('Tarsus',ank,fore,d*(ank-knee))]:
            axis=(end-start)/np.linalg.norm(end-start)
            # Axial stretch exp(dx), both transverse stretches exp(−dx/2).
            dt=d*(1.5*np.outer(axis,axis)-.5*np.eye(3))
            for which in ('Prox','Dist'):
                j=body.INDEX[side+part+which]
                du[j]=dt@(cc[j]-start)+extra
                dv[j]=dt@second[j]+second[j]@dt.T
        du[body.INDEX[side+'PesDigits']]=d*(fore-knee)
        ids=[j for j,n in enumerate(body.TAG) if n.startswith(side) and any(k in n for k in ('Shank','Tarsus','PesDigits','Thigh'))]
        for j in ids:
            for a in (0,2):
                diff=cc[j,a]-hip[a]
                swing0+=mass[j]*(diff**2+second[j,a,a])
                swings+=mass[j]*(2.*diff*du[j,a]+dv[j,a,a])
    com=mass@cc/mass.sum()
    dcom=mass@du/mass.sum()
    # The derivative of translation to the centre cancels by the first moment.
    yaw0=0.;dyaw=0.
    for a in (0,1):
        diff=cc[:,a]-com[a]
        yaw0+=mass@(diff**2+second[:,a,a])
        dyaw+=mass@(2.*diff*du[:,a]+dv[:,a,a])
    np.testing.assert_allclose(yaw0,b['inertia'][0,2,2],rtol=1.e-13)
    np.testing.assert_allclose(swing0,b['legI'][0],rtol=1.e-13)
    hip=1./3.+leg
    return dict(relative_leg=leg,hip=hip,turn=-2./3.-dyaw/yaw0,acc=-hip,
        log_swing=swings/swing0-2.*leg,support=com[0]/body.C0[0],
        dsupport=(dcom[0]+com[0]/3.)/body.C0[0],yaw0=yaw0,body_x=com[0])
def mass_tangent(model):
    w=model.w
    y=shape_tangent(w)
    ang=w.turnslope*(.7*w.turn_gain*y['turn']+.3*y['acc'])
    control=w.biteslope*(w.inc*w.exp_bite+1.-w.inc)
    encounter=w.search+.35*y['relative_leg']
    su=y['support'];dv=y['dsupport']
    metabolic=(1.-w.travel)*w.basal+w.travel*(1.-.77*y['hip']+.15*y['log_swing'])
    # The positive-part squared terms for bending and heat have derivative zero at the reference.
    cost=metabolic+2.*w.support_cost*su*dv/(1.+w.support_cost*(su*su-1.))
    rel=(model.masses/w.carry)**(3.*w.shape)
    recovery=np.repeat(rel/(1.+rel),model.m.n)
    return ang,control,encounter,cost,.90,recovery
