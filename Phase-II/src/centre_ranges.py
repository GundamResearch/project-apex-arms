"""CP3c. Centre perturbations via a global Hessian bound and spherical constraints."""
from transverse import *
from scipy.spatial.transform import Rotation
from scipy.linalg import block_diag
import json
LOC=TRANS/'uncertainty'
def dataset():
    return [(20,'17.6148','17.6149',['41.239','31.496','19.145','6.617']),
            (25,'9.5553','9.5554',['21.318','11.401']),
            (30,'1.3591','1.3592',['0.898'])]
def rim(s,h):
    a,b,c=fixed()[3:6]
    return add(mul(rad(s).cos(),a),mul(rad(s).sin(),add(mul(rad(h).cos(),b),mul(rad(h).sin(),c))))
def numeric(sign,R,s):
    p,q=map(floatv,fixed()[:2]);a,b,c=map(floatv,fixed()[3:6]);r=float(R)/1000.
    t=60 if sign==1 else 72
    def trial(h,want=False):
        axis=math.cos(math.radians(s))*a+math.sin(math.radians(s))*(b*np.cos(np.deg2rad(h))+c*np.sin(np.deg2rad(h)))
        n=Rotation.from_rotvec(np.deg2rad(-t)*axis).apply(Y)
        u,v=p,q
        I=np.eye(3)
        for i in range(160):
            pu=u/np.linalg.norm(u);qu=v/np.linalg.norm(v)
            Tp=sign*.5*I-.14*(I-np.outer(pu,pu))/np.linalg.norm(u)
            Tq=sign*.5*I+.14*(I-np.outer(qu,qu))/np.linalg.norm(v)
            H=np.stack([-Tp,Tp-Tq,Tq])
            g=H@n;mag=np.linalg.norm(g,axis=1);step=-g/mag[:,None]
            u0,v0=u,v
            u=p+r*(step[1]-step[0]);v=q+r*(step[2]-step[1])
            if np.linalg.norm(u-u0)+np.linalg.norm(v-v0)<1.e-15:break
        if not want:return float(n@(sign*.5*(u+v)+.14*(v/np.linalg.norm(v)-u/np.linalg.norm(u))))
        bounds=.14/np.sqrt(3)/(np.array([np.linalg.norm(p),np.linalg.norm(q)])-2*r)**2
        D=np.array([[-1,1,0],[0,-1,1]])
        J=np.diag(mag/(2*r))-D.T@np.diag(bounds)@D
        L=H.transpose(1,0,2).reshape(3,9)
        C=np.linalg.eigvalsh(L@np.kron(np.linalg.inv(J),I)@L.T/4)[-1]+1.e-8
        return dict(az=str(h),t=t,sign=sign,directions=[list(map(str,v)) for v in step],C=str(C))
    h=minimize_scalar(trial,bounds=(30,330),method='bounded',options={'xatol':1.e-12}).x
    return trial(h,True)
def conditioned(spec,z):
    s=spec['cap'];r=val(spec['r_mm'])/1000;sign=z['sign']
    assert sign in (1,-1) and 60<=int(z['t'])<=72 and r>0
    n0=rot(rim(s,z['az']),-rad(z['t']))(Y)
    d=[list(map(val,v)) for v in z['directions']]
    b=[mul(r/norm(v),v) for v in d]
    p,q=fixed()[:2];assert min(norm(p),norm(q))>2*r
    u=add(p,add(b[1],mul(-1,b[0])));v=add(q,add(b[2],mul(-1,b[1])))
    m=val('.14')
    G=mul(val(sign)/2,add(u,v))
    W=mul(m,add(mul(1/norm(v),v),mul(-1/norm(u),u)))
    return n0,b,p,q,u,v,G,W,r,sign,m
def pivot(M):
    n=len(M);result=[]
    for i in range(n):
        h=M[i][i];assert h>0,(i,h)
        result.append(float(h.lower()))
        for j in range(i+1,n):
            f=M[j][i]/h
            for k in range(j,n):
                M[j][k]-=f*M[i][k]
                M[k][j]=M[j][k]
    return result
def quadratics(spec,z):
    n0,b,p,q,u,v,G,W,r,sign,m=conditioned(spec,z)
    C=val(z['C']);x=add(G,W)
    def derivative(y,d):
        n=norm(y)
        return [[val(sign)*int(i==j)/2+d*m*(int(i==j)-y[i]*y[j]/(n*n))/n for j in range(3)] for i in range(3)]
    T,U=derivative(u,-1),derivative(v,1)
    L=[[-a for a in h]+[a-c for a,c in zip(h,k)]+k for h,k in zip(T,U)]
    g=[[dot(n0,[h[3*i+j] for h in L]) for j in range(3)] for i in range(3)]
    alpha=[norm(gi)/r for gi in g]
    residual=2*r*sum(norm(add(h,mul(f,d))) for h,f,d in zip(g,alpha,b))
    M,N=[m/A(3).sqrt()/(norm(y)-2*r)**2 for y in (p,q)]
    J=[[alpha[0]/2-M,M,A(0)],[M,alpha[1]/2-M-N,N],[A(0),N,alpha[2]/2-N]]
    block=[[J[i//3][j//3]*int(i%3==j%3) for j in range(9)]+[h[i]/2 for h in L] for i in range(9)]
    block+=[[x/2 for x in L[i]]+[C*int(i==j) for j in range(3)] for i in range(3)]
    piv=pivot(block)
    vec=add(x,mul(2*C,n0));target=val(spec['margin_mm'])/1000+2*C+residual
    for i,j in ((60,60),(60,72),(72,72)):
        Q,H,k=abc(vec,i,j,0)
        yield (Q,H,k-(1+trig(i)*trig(j))*target),min(piv)
def propose(coeff,s0):
    # This entire search is disposable. Only the two selected decimals enter the certificate.
    _,_,_,A0,B0,C0,_,_=fixed();a,b,c=map(floatv,(A0,B0,C0))
    Q,L,K=coeff
    M=np.stack([floatv(w) for w in Q]);s=floatv(L);k=float(K.mid())
    if not np.any(s) and not np.any(M):return [str(k/2.),'0']
    t=math.radians(s0);co=math.cos(t);si=math.sin(t)
    centre=co*a
    def at(angle):return centre+si*(math.cos(angle)*b+math.sin(angle)*c)
    def value(az):
        q=at(az)
        return (M@q+s)@q
    ang=np.arange(24)*np.pi/12.
    start=min(ang,key=value)
    opt=minimize_scalar(value,bounds=(start-.35,start+.35),method='bounded',options=dict(xatol=1.e-12))
    h=at(opt.x)
    lam=float(-((h-centre)@(2*M@h+s))/(2.*si*si))
    nu=float(a@(2.*(M@h+lam*h)+s))
    return [str(lam),str(max(0.,nu))]
def prove(coeff,parameters,s0):
    Q,L,C=coeff;origin=fixed()[3]
    lam,nu=map(val,parameters)
    assert nu>=0
    # LDLᵀ test. The fourth pivot supplies a lower bound even without
    # normalizing the homogeneous quadratic form.
    u=[(p-nu*h)/2 for p,h in zip(L,origin)]
    R=[[(q+lam if i==j else q) for j,q in enumerate(row)]+[u[i]] for i,row in enumerate(Q)]
    R.append(u+[C-lam+nu*rad(s0).cos()])
    for i in range(4):
        d=R[i][i]
        if not d>0:return None
        for j in range(i+1,4):
            f=R[j][i]/d
            for k in range(j,4):
                R[j][k]-=f*R[i][k]
                R[k][j]=R[j][k]
    return d
def construct(cap,r,margin):
    spec=dict(cap=cap,r_mm=r,margin_mm=margin)
    proposals=[]
    for sign in (1,-1):
        z=numeric(sign,r,cap);z['lambda_nu']=[]
        for j,(coeff,piv) in enumerate(quadratics(spec,z)):
            w=propose(coeff,cap);z['lambda_nu'].append(w)
            d=prove(coeff,w,cap)
            assert d is not None,(spec,z,j,piv,w)
        proposals.append(z)
    return dict(spec=spec,proposals=proposals)
def confirm(record):
    spec=record['spec'];bounds=[];pivots=[]
    assert [z['sign'] for z in record['proposals']]==[1,-1]
    for z in record['proposals']:
        for (coeff,piv),w in zip(quadratics(spec,z),z['lambda_nu'],strict=True):
            d=prove(coeff,w,spec['cap']);assert d>0
            bounds.append(float(d.lower()));pivots.append(piv)
    return dict(**spec,smallest_block_pivot=min(pivots),polynomial_min=min(bounds))
def failure(cap,r):
    return dict(spec=dict(cap=cap,r_mm=r),point=numeric(1,r,cap))
def confirm_failure(record):
    spec,z=record['spec'],record['point']
    n0,b,p,q,u,v,G,W,r,sign,m=conditioned(spec,z)
    assert sign==1
    ys=1000*dot(n0,G);yw=1000*dot(n0,W)
    assert ys<0 and yw>0 and yw+ys<val(spec.get('upper_mm','0'))
    return dict(**spec,scale_mm=str(ys),exchange_mm=str(yw),gap_mm=str(ys+yw),delta_mm=[[float((a*1000).mid()) for a in h] for h in b])
def run():
    init(144);LOC.mkdir(exist_ok=True,parents=True)
    design=[];counter=[]
    for s,low,high,M in dataset():
        for r,m in zip(['1','5','10','15'],M):
            design.append(construct(s,r,m))
            z=failure(s,r);z['spec']['upper_mm']=str(F(m)+F(1,1000))
            z['spec']['upper_mm']=f'{float(F(z["spec"]["upper_mm"])):.3f}'
            counter.append(z)
        design.append(construct(s,low,'0'))
        counter.append(failure(s,high))
    put(LOC/'records.json',dict(positive=design,witness=counter))
    init(224);data=get(LOC/'records.json')
    x=[confirm(o) for o in data['positive']]
    y=[confirm_failure(o) for o in data['witness']]
    put(LOC/'verification.json',dict(positive=x,witness=y))
    dump(LOC/'bounds.csv',x)
    for h,k in zip(x,y):print(h['cap'],h['r_mm'],h['margin_mm'],h['polynomial_min'],k['r_mm'],k['gap_mm'][:16])
if __name__=='__main__':run()
