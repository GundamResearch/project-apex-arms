"""BE. Full-tensor mass and allocation reference, independent of the compiled form."""
from io_apex import *
from mechanics import M0,H0,I0,F0,DISTAL,BASE,P0,V0,JOINT,C0,REF,TAG,shell,base_swing,seg
import numpy as np,pandas as pd
from scipy.special import expit,logit
from functools import lru_cache
from dataclasses import dataclass,asdict
B=OUT/'anatomy'
@dataclass(frozen=True)
class Locus:
    gene:str;initial:float;lo:float;hi:float;sd:float;meaning:str;source:str
def info(name,lo,hi,sd,meaning,code='H',initial=0.):return Locus(name,initial,lo,hi,sd,meaning,code)
LOC=[
info('mass',-1.61,.75,.052,'log total body mass relative to 7206.50 kg','S'),
info('head',-.27,.25,.012,'log transverse skull factor','S'),
info('hind',-.185,.185,.008,'residual log distal length','S'),
info('arm',-.65,.84,.037,'log arm length factor','A'),
info('flex',-.83,1.43,.052,'log arm contractile area factor','A'),
info('arc',-.76,.64,.030,'log angular excursion factor','A'),
info('grip',-.59,.72,.032,'log contact retention factor','A'),
info('crown',-.38,.38,.017,'log crown height factor','T'),
info('girth',-.32,.32,.015,'log tooth width factor','T'),
info('curve',-.50,.50,.024,'log relative tooth hook','T'),
info('tail',-.26,.21,.011,'log tail length factor','S'),
info('depth',-.216,.215,.010,'log tail radius factor','S'),
info('caudal',-.96,.96,.046,'shift in log odds of tail contractile fraction'),
info('neck',-.235,.235,.011,'log neck length factor','S'),
info('nflex',-.55,.55,.027,'log neck contractile area residual'),
info('coat',-5.3,1.8,.14,'log odds of insulated area fraction','I',-2.75),
info('loft',-1.55,1.55,.068,'log loft relative to 9 mm','I'),
info('sight',-.46,.42,.021,'log visual cue acuity','V'),
info('scent',-.46,.42,.021,'log olfactory cue acuity','V'),
info('learn',0.,1.,.034,'within-life updating gain','L',.24),
info('retain',0.,1.,.034,'persistence of past outcomes','L',.5),
info('prefer',-1.25,1.25,.055,'innate prey size preference'),
info('persist',-1.,1.,.046,'pursuit persistence'),
info('detour',-1.,1.,.046,'indirect approach preference'),
info('social',0.,1.,.033,'attention to conspecific information','L',.16)]
KEYS=[q.gene for q in LOC];NG=len(LOC)
G0,MIN,MAX,SD=np.array([[q.initial,q.lo,q.hi,q.sd] for q in LOC]).T
assert NG==25
CREDIT={'S':'Sellers-derived baseline geometry and existing body model','A':'BA arm archive and posed Jacobians','T':'Gignac & Erickson supplement, anterior area profile','I':'Bell et al. scale occurrences, no recovered animal-wide coverage','V':'Zelenitsky et al. and Witmer & Ridgely, sensory anatomy only','L':'Dunlap & Stephens and learning literature as conceptual motivation','H':'model hypothesis'}
GROUPS=[[0,1],[2],[3],[4],[12,13,14,22,23,24],[5,6,15,16],[7,8,9,10,17,18,19,20],[11,21]]
GM=np.array([BASE[q].sum() for q in GROUPS])
H,N,T,Y,A,L1,L2,L3=GM
MUS=M0*.5
PECT=14.;DENT=5.
MT=370./Y
NROOT=2.56;SPAN=1.18
MEAT=16.8/3.33
def fmr(M,spec=.5):
    a=.10916*M**.8149;b=.8041443*M**.7173
    return a**(1-spec)*b**spec
def readgenes(g):
    x=np.asarray(g,float).reshape(-1,NG)
    return x.T
def neural(V,S,alpha,memory,social):
    return .44*V**2+.44*S**2+1.2*alpha**2+.70*memory**2+.35*social**2
NEURAL0=neural(1.,1.,*G0[19:21],G0[24])
COAT0=6.*expit(G0[15])
def allocate(g):
    x,h,z,al,am,ar,ag,tc,tw,tk,tl,tr,tm,nl,nm,fe,ft,vi,ol,la,mem,pref,stay,ind,so=readgenes(g)
    s=np.exp(x/3);r=np.exp(x);d=np.exp(z+DISTAL*x)
    b,l,m,j,u,c,w,k,t,y,n,f,v,o=np.exp([h,al,am,ar,ag,tc,tw,tk,tl,tr,nl,nm,vi,ol])
    cover=expit(fe);loft=np.exp(ft)
    neuro=neural(v,o,la,mem,so)
    wt_head=((H-DENT-NEURAL0)*b**2+DENT*c*w*w+neuro)/H
    wt_neck=n*b*(1+(f-1)*62/N)
    wt_tail=t*y**2
    tail_fraction=expit(tm+logit(MT))
    bone=(l*m)**.5*u**.25
    wt_arm=l*(4*m+2*bone+(A-6.)*np.sqrt(m)*u**.4)/A
    pec=PECT*l**.6*m*j**.55*u**.22
    coat=6.*cover*loft
    w0=1.-(H*(wt_head-1)+N*(wt_neck-1)+Y*(wt_tail-1)+A*(wt_arm-1)+pec-PECT+coat-COAT0)/(T+L1+L2+L3-PECT-COAT0)
    torso=((T-PECT-COAT0)*w0+pec+coat)/T
    mbase=MUS-120.87040791406045-62.-370.-4.-PECT
    muscle=mbase*w0+120.87040791406045*b*b+62*n*b*f+tail_fraction*Y*wt_tail+4*l*m+pec
    mineral=150*b*b+19*n*b+93*wt_tail*(1-tail_fraction)/(1-MT)+2*l*bone+(1026-150-19-93-2)*w0
    mult=np.stack([wt_head,wt_neck,torso,wt_tail,wt_arm,w0,w0,w0],1)
    return dict(s=s,r=r,d=d,w=w0,mult=mult,pc=pec,coat=coat,tail_fraction=tail_fraction,neural=neuro,
        muscle=muscle*r,mineral=mineral*r,body_remain=(M0-muscle-mineral)*r,bone=bone,bite=F0*(s*b)**2)
def axis(v):return v/np.linalg.norm(v)
def direction(gid,k):
    along=np.array([1.,0.,0.])
    if gid==0:return np.array([3.74,0.,.05]),along
    if gid==1:return np.array([NROOT,0.,0.]),along
    if gid==2:return np.zeros(3),along
    if gid==3:return np.array([-.58,0.,0.]),along
    side='Right' if TAG[k].startswith('Right') else 'Left'
    hip,knee,ankle,mtp=[seg(side,u) for u in ['Hip','Knee','Ankle','MTP']]
    if gid==4:
        sh=seg(side,'Shoulder')
        return sh,axis(P0[k]-sh)
    if gid==5:return hip,axis(knee-hip)
    if gid==6:
        if 'Shank' in TAG[k]:return knee,axis(ankle-knee)
        return ankle,axis(mtp-ankle)
    return mtp,along
def standardize(g):
    a=allocate(g);k=len(a['r'])
    u=np.ones(k)
    h,l,t,n=np.exp(readgenes(g)[[1,3,10,13]])
    fac=np.stack([u,n,u,t,l,u,a['d'],u],axis=1)
    radius=np.sqrt(a['mult']/fac)
    return a,fac,radius
def tensor(g,details=False):
    q=readgenes(g)
    a,f,y=standardize(g)
    n=f.shape[0]
    wt=np.empty((n,25));xy=np.empty((n,25,3));Z=np.empty((n,25,3,3))
    eye=np.eye(3);long=eye[0]
    for j,indices in enumerate(GROUPS):
        for k in indices:
            anchor,v=direction(j,k)
            A=y[:,j,None,None]*eye+(f[:,j]-y[:,j])[:,None,None]*np.outer(v,v)
            shift=0.
            if j==0:shift=(f[:,1]-1)[:,None]*SPAN*long
            if (j==6 and 'Tarsus' in TAG[k]) or j==7:
                side='Right' if TAG[k].startswith('Right') else 'Left'
                move=seg(side,'Ankle' if j==6 else 'MTP')-seg(side,'Knee')
                shift=(a['d']-1)[:,None]*move
            Z[:,k]=A@V0[k]@A.swapaxes(-1,-2)
            xy[:,k]=anchor+A@(P0[k]-anchor)+shift
            wt[:,k]=a['mult'][:,j]*BASE[k]
    wt*=a['r'][:,None];xy*=a['s'][:,None,None];Z*=a['s'][:,None,None,None]**2
    m=wt.sum(1);cm=(xy*wt[:,:,None]).sum(1)/m[:,None]
    d=xy-cm[:,None,:]
    outer=Z+d[:,:,:,None]*d[:,:,None,:]
    second=np.einsum('ij,ijkl->ikl',wt,outer)
    I=np.trace(second,axis1=1,axis2=2)[:,None,None]*eye-second
    swing=np.zeros(n)
    for side in ('Right','Left'):
        v=[k for u in GROUPS[5:] for k in u if TAG[k].startswith(side)]
        off=xy[:,v]-a['s'][:,None,None]*seg(side,'Hip')
        swing+=np.sum(wt[:,v]*(Z[:,v,0,0]+Z[:,v,2,2]+off[:,:,0]**2+off[:,:,2]**2),axis=1)
    hip=a['s']*(H0-(a['d']-1)*(seg('Right','MTP')-seg('Right','Knee'))[2])
    length=a['s']*(REF['total_length']+SPAN*(f[:,1]-1)+(-.58-REF['tail_x'])*(f[:,3]-1))
    if details:return dict(**a,cm=cm,wt=wt,ctr=xy,V=Z,I=I,swing=swing,hip=hip,length=length)
    g=q.T
    return dict(kg=m,cx=cm[:,0],cy=cm[:,1],cz=cm[:,2],yaw=I[:,2,2],pitch=I[:,1,1],roll=I[:,0,0],swing=swing,hip=hip,length=length,
                bite=a['bite'],w=a['w'],muscle=a['muscle'],mineral=a['mineral'],pc=a['pc']*a['r'],coat=a['coat']*a['r'],
                brain_cost_base=a['neural']*a['r'],fmr_lo=fmr(m,0.),fmr_hi=fmr(m,1.),F=a['tail_fraction'],bone=a['bone'])
def export():
    B.mkdir(parents=True,exist_ok=True)
    dump(B/'genes.csv',[dict(code=k,**asdict(l),background=CREDIT[l.source],limits='Hypothetical range, root and variance unless specified in methods') for k,l in enumerate(LOC)])
    z=pd.read_csv(INPUT/'traits'/'Gignac-S2-pressure.csv')
    u=z.groupby('depth_mm')[['area_mm2','F_N','pred_MPa']].median()
    u['pressure_from_medians']=u.F_N/u.area_mm2
    u.to_csv(B/'median_tooth.csv')
    rows=[]
    for m in (1425.,1985.,M0):
        for y in (0.,.5,1.):
            rows.append(dict(kg=m,mammal_weight=y,MJd=fmr(m,y),kg_fresh=fmr(m,y)/MEAT))
    dump(B/'energy.csv',rows)
    assert [round(a['kg_fresh'],1) for a in rows[:6] if a['mammal_weight']!=.5]==[8.,29.2,10.5,37.]
    x=tensor(G0,True);y=shell(0.,0.,0.,details=True)
    for k in ['wt','ctr','V']:assert np.max(abs(x[k]-y[k]))<1e-9,k
    assert np.max(abs(x['I']-y['inertia']))<1e-8
    put(B/'ancestor.json',{k:float(v[0]) for k,v in tensor(G0).items()})
if __name__=='__main__':export()