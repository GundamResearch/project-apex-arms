"""Algebra of the fast whole-body model. The same expression graph is emitted for the CPU and CUDA.
Absolute feasibility and performance claims are conditional on this surrogate. See PROTOCOL.md.
"""
from design import *
import operator,functools
class Ops:
    sqrt=staticmethod(np.sqrt)
    cbrt=staticmethod(np.cbrt)
    lo=staticmethod(np.minimum)
    hi=staticmethod(np.maximum)
def reduce(fn,*a):return functools.reduce(fn,a)
def geom(a,ops=Ops):
    s,h,hw,n,l,b,t,r,f,d,m,p,w,j,k,ta,u,v,hb,fb,sb,mb,pb,lev,row,count,dent,fa,sa,ma=a
    sqrt=ops.sqrt
    mw=[j,k,1.,ta,r*r,u,v,.65*v+.35,1.]
    bw=[hb,n,1.,t,r*r,fb,sb,mb,pb]
    us=sum(float(U[i])*mw[i] for i in range(9))/float(U.sum())
    bs=sum(float(K[i])*bw[i] for i in range(9))/float(K.sum())
    mu=[z/us for z in mw]
    bo=[z/bs for z in bw]
    kg=[float(P[i])+float(U[i])*mu[i]+float(K[i])*bo[i] for i in range(9)]
    mr=[kg[i]/float(M[i]) for i in range(9)]
    lengths=[h,n,l,t,r,f,d,m,p]
    aspect=[hw,1.,b,1.,1.,1.,1.,1.,1.]
    wy=[sqrt(mr[i]*aspect[i]/lengths[i]) for i in range(8)]+[w]
    dz=[wy[i]/aspect[i] for i in range(8)]+[mr[8]/(p*w)]
    # Group transforms in the reference bind pose. Head, neck and tail use a continuous
    # longitudinal map anchored at sacrum (-0.68), shoulder (2.50), jaw hinge (3.80).
    # Left and right groups are mirrored. Within-group covariance transforms by A C A^T.
    hip=wy[2]
    starts=[3.8,2.5,0.,-.68]
    targets=[2.50*l+1.30*n,2.50*l,0.,-.68*l]
    groups=[]
    for i in range(4):
        _,pos,C=R[i]
        x=targets[i]+(float(pos[0])-starts[i])*lengths[i]
        y=float(pos[1])*wy[i];z=float(pos[2])*dz[i]
        groups.append((x,y,z,lengths[i],0.,dz[i],wy[i]))
    sh=PIV['Shoulder'];_,pos,C=R[4]
    groups.append((float(sh[0])*l+float(pos[0]-sh[0])*r,
        float(sh[1]*-1)*hip+float(pos[1]+sh[1])*r,float(sh[2])*dz[2]+float(pos[2]-sh[2])*r,r,0.,r,wy[4]))
    x0,z0=0.,0.
    for i,(j0,j1) in enumerate([('Hip','Knee'),('Knee','Ankle'),('Ankle','MTP'),('MTP',None)],5):
        A=PIV[j0];L=lengths[i]
        _,pos,C=R[i]
        X=x0+float(pos[0]-A[0])*L
        Z=z0+float(pos[2]-A[2])*(L if i!=8 else dz[i])
        Y=float(pos[1])*hip
        if j1:
            ax=PIV[j1]-A
            x0=x0+float(ax[0])*L;z0=z0+float(ax[2])*L
            ex,ez=ax[[0,2]]/np.linalg.norm(ax[[0,2]])
            axx=dz[i]+float(ex**2)*(L-dz[i]);axz=float(ex*ez)*(L-dz[i]);azz=dz[i]+float(ez**2)*(L-dz[i])
        else:axx=L;axz=0.;azz=dz[i]
        groups.append((X,Y,Z,axx,axz,azz,wy[i]))
    foot_drop=float(ref['hip_origin'][2]+PIV['MTP'][2])
    hip_height=(-z0+foot_drop*dz[8])*s
    cx=sum(G[0]*mass for G,mass in zip(groups,kg))/M0
    cz=sum(G[2]*mass for G,mass in zip(groups,kg))/M0
    cy=sum(groups[i][1]*kg[i] for i in range(4))/M0
    iy=0.
    for i,(X,Y,Z,axx,axz,azz,ay) in enumerate(groups):
        C=R[i][2]
        vxx=float(C[0,0])*axx*axx+2*float(C[0,2])*axx*axz+float(C[2,2])*axz*axz
        iy=iy+kg[i]*(vxx+float(C[1,1])*ay*ay+(X-cx)*(X-cx)+Y*Y)
    s2=s*s;s3=s2*s
    yaw=(iy-cy*cy*M0)*s2*s3
    snout=(targets[0]+(ref['head_x']-3.80)*h)*s
    end=(targets[3]+(ref['tail_x']+.68)*t)*s
    return dict(groups=groups,muscle_ratio=mu,bone_ratio=bo,group_kg=kg,group_ratio=mr,wy=wy,dz=dz,hip_height=hip_height,cx=cx*s,cy=cy*s,cz=cz*s,
        mass=M0*s3,yaw=yaw,reach=snout,tailtip=end,length=snout-end)
def evaluate(a,ops=Ops,detail=False):
    s,h,hw,n,l,b,t,r,f,d,m,p,w,j,k,ta,u,v,hb,fb,sb,mb,pb,lev,row,count,dent,fa,sa,ma=a
    sqrt,cbrt,lo,hi=ops.sqrt,ops.cbrt,ops.lo,ops.hi
    mn=lambda *a:reduce(lo,*a)
    mx=lambda *a:reduce(hi,*a)
    gg=geom(a,ops)
    s2=s*s;s3=s*s2
    mass=gg['mass'];weight=g*mass
    W,H,mu,bo,mr=gg['wy'],gg['dz'],gg['muscle_ratio'],gg['bone_ratio'],gg['group_ratio']
    pelvic=W[2]; hip=gg['hip_height'];height=hip+gg['cz']; I=gg['yaw']
    leg=hip/float(ref['hip_origin'][2]);leg0=leg/s
    c=gg['cx'];reach=gg['reach']
    # Jaw. The same target clearance is applied to every candidate. Treating the two
    # tooth rows as opposing radii gives theta=2 asin(gap/2r), with a cubic approximation.
    out5=.95*h*s*(.5+.5*row); out12=.67*h*s*row
    lf=sqrt(h*H[0])
    arm=lev*(.6*h+.4*H[0])
    torque=bench['bite']['torque_Nm']*s3*mu[0]*arm/lf
    gap=.26
    sinhalf=gap/(2*out5);theta=2*sinhalf+sinhalf**3/3.
    strain=.290*arm*theta/(.3741111*lf)
    force_len=hi(.45,1.-1.85*(strain-.18)*(strain-.18))
    bite=torque/out5*force_len
    bite12=torque/out12;tip=torque/(1.30*h*s)
    close=strain/3.2
    # Tooth arc. Crown scale obeys cubic mass conservation. Area is evaluated at
    # the same RELATIVE depth (13 mm for Stan). Packing and bending remain checks.
    tooth=cbrt(bo[0]*dent*12./count)
    pitch=(1.30-.67*row)*h/.63
    pack=(count/12)*tooth/pitch
    pressure=bite/(108.692*tooth*tooth*s2)
    crown_margin=1.32*BITE*s2*tooth*tooth/bite
    bonejaw=bo[0]*(1-.09*dent)/.91
    cranium_margin=1.32*BITE*.95*s3*(bonejaw/h)*H[0]/(bite*out5)
    # Neck extensor capacity vs. gravitational pitch plus an assumed small externally
    # supported share of the bite. Internal tooth reactions are NOT added in full.
    neckbase=2.5*l*s
    grav=g*s3*(gg['group_kg'][0]*(gg['groups'][0][0]*s-neckbase)+gg['group_kg'][1]*(gg['groups'][1][0]*s-neckbase))
    neck_torque=300000.*(.48*float(U[1])*mu[1]+.026*float(U[2])*mu[2])*s2/(1060.*.30*n)*(.20*W[1]*s)
    neck_need=grav+.08*bite*(1.30*n*s+out5)
    neck_margin=neck_torque/neck_need
    # Structural screening at v=4 m/s. Components at the limiting pixel in S4
    # rescale as F/A, Mx/(A*dy), My/(A*dx); see stage 2 for all pixels and times.
    area=[bo[5]/f,bo[6]/d,bo[7]/m]
    ax=[sqrt(q*a) for q,a in zip(area,[fa,sa,ma])]
    ay=[q/x for q,x in zip(area,ax)]
    armL=[.68*f+.32*leg0,.68*d+.32*leg0,.58*m+.42*p]
    sig=[]
    for i,(F,Mx,My) in enumerate([(2.27,40.96,42.01),(10.88,68.73,-3.89),(7.55,76.75,15.75)]):
        sig.append(s*(F+armL[i]*(Mx/ay[i]+My/ax[i]))/area[i])
    vstar=5.559061509774953*sqrt(leg)
    q4=.46+.54*(4./vstar)**2
    stress4=mx(*sig)*q4
    cap=100./stress4
    # One-side actuator budgets at the upper end of the XML-PCSA scale. EMA is an
    # effective horizontal moment ratio, not a measured fossil parameter.
    hp=(.33*mu[3]+.43*mu[5]+.24*mu[2])/(.75*f+.25*t)
    dp=(.20*mu[5]+.74*mu[6]+.06*mu[7])/(.72*d+.28*m)
    Fh=300000.*HIP_PCSA*s2*hp*.077*sqrt(pelvic*ax[0])/f
    Fd=300000.*ANK_PCSA*s2*dp*.086*sqrt(ax[1]*ax[2])/(.65*m+.35*p)
    # Support anchors estimated from the 0.5 / 99.5 percentiles of the S4 contact trace.
    front=1.22*leg+.25*p*s
    rear=.20*leg+.14*p*s
    lateral=(.455*pelvic+.09*w)*s
    balance=mn(front-c,c+rear)/height
    lat=g*lateral/height
    normal_q=.46+.54*(2.5/vstar)**2
    reserve=sqrt(hi(0.,1.-(mx(*sig)*normal_q/115.)**2))
    accel=mn(Fh/mass,Fd/mass,.65*g,g*(c+rear)/height)*reserve
    brake=mn(1.09*Fd/mass,1.18*Fh/mass,.65*g,g*(front-c)/height)*sqrt(hi(.02,1-(stress4/118.)**2))
    # In-place yaw, constant opposite foot forces; no claim of a measured turn rate.
    yawforce=mn(.63*Fh,.69*Fd,.32*weight)
    alpha=yawforce*.455*pelvic*s/I
    pivot=sqrt(2*np.pi/alpha)
    # Positive-work index at four metres per second; distinct from metabolic COT.
    T=1.05972657067*sqrt(leg)*sqrt(sqrt(vstar/4.))
    step=4.*T*.5
    ss=step/(hip*2.)
    phi=ss+ss**3/6.
    Ileg=0.
    for idx in range(5,9):
        X,Y,Z,xx,xz,zz,wy=gg['groups'][idx]
        C=R[idx][2]
        Ileg=Ileg+.5*gg['group_kg'][idx]*s3*s2*(X*X+Z*Z+float(C[0,0])*(xx*xx+xz*xz)+float(C[2,2])*(zz*zz+xz*xz)+2*float(C[0,2])*xz*(xx+zz))
    omega=np.pi*phi/(.46*T)
    swing=.5*Ileg*omega*omega/mass
    collide=.5*16.*4.*ss*ss*(1-ss*ss)
    cost=(.55*swing+.42*collide+.4*g*.026*hip)/step
    contact=s2*p*w*.526192*.530073*.57
    pressure_kpa=1.55*weight/contact/1000.
    # Necessary conditions, never treated as biological proof. Score >= 1 passes.
    checks=[
        mn(W[0]/.69,1.46/W[0],H[0]/.70,1.40/H[0],(mu[0]/lf)/(h*W[0])/.56,1.50*h*W[0]*lf/mu[0]),
        mn(W[1]/.68,1.54/W[1],W[3]/.68,1.45/W[3],H[2]/.74,1.35/H[2],pelvic/.78,1.39/pelvic),
        mn(H[8]/.62,1.50/H[8],.61/W[5]*pelvic/.46,.70/W[6]*pelvic/.46,.65*W[7]/.46),
        mn(1.27/pack,pack/.68,.36/strain,1.36*h/arm,1.39*W[0]/lev,crown_margin,cranium_margin),
        mn(neck_margin,mu[2]/.81,bo[2]/.82,bo[3]/t/.63),
        mn(balance/.20,lat/1.36,cap,brake/1.2,accel/1.5),
        mn(1.32*W[5]/mx(ax[0],ay[0]),1.32*W[6]/mx(ax[1],ay[1]),1.34*W[7]/mx(ax[2],ay[2]),bo[8]/(p*w)/.60),
        mn(1090./pressure_kpa,reach/3.77,gg['length']/8.7,1.35*H[8]/sqrt(bo[8]/p),bo[0]/(h*W[0])/.58)]
    out=dict(bite=bite,accel=accel,alpha=alpha,margin=cap,cost=cost,reach=reach,brake=brake,lat=lat,foot_kpa=pressure_kpa,
        feasible=mn(*checks),mass=mass,yaw=I,length=gg['length'],cx=c,cz=height,neck=neck_margin,posterior=bite12,
        P1=tip,tooth_MPa=pressure,close_s=close,hip=hip,turn90=pivot,head_margin=lo(crown_margin,cranium_margin))
    if detail:
        out.update(dict(shape=gg,checks=checks,sigma=sig,ax=ax,ay=ay,area=area,armL=armL,hip_force=Fh,distal_force=Fd,contact=contact,
          front=front,rear=rear,lateral=lateral,neck_torque=neck_torque,neck_need=neck_need,strain=strain,arm=arm,lf=lf,Ileg=Ileg,
          swing=swing,collide=collide,step=step,period=T,vstar=vstar,force_len=force_len,pack=pack,crown=tooth,torque=torque,out5=out5,
          out12=out12,crown_margin=crown_margin,cranium_margin=cranium_margin,leg=leg,hip_ratio=hp,distal_ratio=dp))
    return out
OUT=list(evaluate(X0))
if __name__=='__main__':
    out=evaluate(X0,detail=True)
    print({a:round(float(b),5) for a,b in out.items() if np.isscalar(b)})
    print('reference',M0,I0,'constraints',out['checks'])
    print('bind',out['shape']['cx'],out['shape']['cy'],out['shape']['cz'])
    assert abs(out['yaw']-I0)<1e-4
    assert out['feasible']>=1