"""Treat reconstructed prey sizes as possible support, never as abundances.
Supplies are prescribed coordinates for hypothesis tests.
"""
from quantitative import *
from functools import cached_property
from scipy.special import softmax,logit,expit
from scipy.optimize import brentq
from scipy.special import ndtr
from ecology import anatomy
import pandas as pd
@dataclass(frozen=True)
class Support:
    kg:tuple
    mix:float=1.
    moment:str='log'
    prior:tuple=()
    def __post_init__(self):
        m=np.array(self.kg)
        if len(m)<2 or not (np.diff(m)>=0).all() or m[0]<=0 or m[-1]<=m[0]:raise ValueError('support')
        if self.moment not in ('log','linear') or self.prior and (min(self.prior)<=0. or len(self.prior)!=len(m)):raise ValueError('prior')
        if not 0<self.mix<=1.:raise ValueError('positive support needed')
    @cached_property
    def loc(self):
        y=np.log(self.kg)
        return (y-y[0])/(y[-1]-y[0])
    @cached_property
    def moment_axis(self):
        y=np.log(self.kg) if self.moment=='log' else np.array(self.kg)
        return (y-y[0])/(y[-1]-y[0])
    def preset(self,f,alpha=None):
        q=self.moment_axis
        if not 0.<f<1.:raise ValueError('fraction')
        if len(q)==2:return np.array([1.-f,f])
        if alpha is not None:
            if len(q)!=3:raise ValueError('need exactly one intermediate mass')
            z=np.array([1.-f-alpha*(1-q[1]),alpha,f-alpha*q[1]])
        else:
            base=np.log(self.prior) if self.prior else np.zeros(len(q))
            lam=brentq(lambda a:softmax(a*q+base)@q-f,-2048,2048,xtol=1.e-13)
            z=softmax(lam*q+base)*self.mix
            z[0]+=(1.-self.mix)*(1.-f);z[-1]+=(1.-self.mix)*f
        if not np.all(z>0.) or abs(z@q-f)>1.e-10 or abs(z.sum()-1.)>1.e-10:raise ValueError(('spectrum',f,alpha,z))
        return z
    def world(self,w):return replace(w,agile_mass=float(self.kg[0]/M0),large_mass=float(self.kg[-1]/M0))
def support_kinetics(w,screen,x,h,z,d,v):
    mass=np.array(screen.kg)/M0
    theta=screen.loc
    # Independent calculation of size-specific interactions.
    move=0.70*w.turn_gain*np.log(v['turn_rel'])+.30*np.log(v['acc_rel'])
    force=np.log(v['bite_N']/F0)+(w.exp_bite-2./3.)*x+(w.head_eff-1.)*2*h
    lock=w.inc*force+(1.-w.inc)*x
    encounter=w.attack*np.exp(w.search*x)*(v['hip_m']/H0*np.exp(-x/3.))**.35
    cost=w.defence*(d-.30)
    values=[]
    if w.response!=3:raise ValueError('support law implements reference response 3')
    for m,q in zip(mass,theta):
        a=move+w.agile_offset+w.speed_scale*np.log(m/.105)
        b=lock+w.jaw_offset-(2./3.)*np.log(m/.96)
        p=expit(w.turnslope*(a[:,None]-(1.-q)*cost))
        j=expit(w.biteslope*(b[:,None]-q*cost))
        values.append(encounter[:,None]*p*j)
    hit=np.column_stack(values)
    frac=(1.+(np.outer(np.exp(-x),mass/w.carry))**(3*w.shape))**(-1./(3*w.shape))
    return hit,frac
class Sizes(Population):
    def __init__(self,w,screen,box=COARSE,alpha0=None):
        w=screen.world(w)
        self.screen=screen;self.alpha0=alpha0
        # Build and replace all resource-specific arrays on the chosen support.
        super().__init__(w,box,Food() if len(screen.kg)==2 else Food(len(screen.kg),1.))
        self.masses=np.array(screen.kg)/M0
        self.strike,self.use=support_kinetics(w,screen,self.x,self.h,self.z,self.d,self.v)
        self.rawuse=self.strike*np.repeat(self.use,self.n,axis=1)
        self.rate=(1.-screen.loc)*w.renewalS+screen.loc*w.renewalL
        self.growth=np.exp(self.rate[:,None]-w.cost*self.d[None,:]**w.convex)
        self.k=np.expm1(self.rate)
        self.basal=self.K()
    def K(self,u=0.,total=1.,alpha=None):
        q=expit(logit(self.w.heavy)+u)
        return self.w.stock*total*self.screen.preset(q,self.alpha0 if alpha is None else alpha)
class SizeIndividuals(Individuals):
    def __init__(self,w,screen,shape=(33,17,17),support=COARSE,alpha0=None,vector=None):
        if vector is None:vector=has_simd()
        self.dll=lib(vector);self.vector=vector
        self.shape=shape;self.box=support
        self.bounds=arr(support.bounds()[:3])
        self.m=m=Sizes(w,screen,lookup_box(shape,support),alpha0)
        self.mesh=m.box.mesh()[:3]
        self.w=m.w;self.food=screen
        self.width=2*m.G*m.n+8
        self.table=arr(np.column_stack([m.strike,m.rawuse,m.cost,m.cap,*[m.v[k] for k in ['bite_N','turn_rel','bend_rel','support_rel','cot_J_kg_m','hip_m']]]))
        self.params=arr(np.r_[m.growth.ravel(),m.src,m.k,m.T[3].T.ravel()])
        if self.table.shape!=(m.N,self.width) or self.table[:,:2*m.G*m.n+2].min()<=0.:raise ValueError('table')
    def evaluate(self,x,interpolation='native'):
        if interpolation!='exact':return super().evaluate(x,interpolation)
        a,h,z=arr(x).T
        w=self.w;d=self.m.d
        v=metrics(a,h,z,distal=w.distal,balance=w.balance,tail=w.tail)
        _,_,need,cap=channel(w,a,h,z,d,v)
        if w.heat:need*=1+w.heat*np.maximum(0.,np.exp(a/3)-1)**2
        A,use=support_kinetics(w,self.food,a,h,z,d,v)
        return np.column_stack([A,A*np.repeat(use,len(d),axis=1),need,cap,*[v[k] for k in ['bite_N','turn_rel','bend_rel','support_rel','cot_J_kg_m','hip_m']]])
def fossil(which='inter',rep='full',mix=1.,moment='log',factor=None):
    a=pd.read_csv(RAW/'edmonto_mass.csv')
    value=a[which+'_kg'].to_numpy(dtype=np.float64)
    if factor is not None:value*=np.asarray(factor)
    p=np.sort(value)
    if rep=='ends':p=p[[0,-1]]
    elif rep=='grid':p=np.geomspace(p[0],p[-1],len(p))
    elif rep=='no_low':p=p[(p<=1500.)|(p>2800.)]
    elif rep=='no_high':p=p[(p<=2800.)|(p>4300.)]
    elif rep=='no_middle':p=p[(p<=1500.)|(p>4300.)]
    elif rep=='split':p=np.r_[np.repeat(p[0],5),np.repeat(p[-1],6)]
    elif rep!='full':raise ValueError(rep)
    return Support(tuple(float(x) for x in p),mix,moment)
def single(theta=.5,w=BASELINE,extremes=None,moment='log'):
    low,high=extremes if extremes else (w.agile_mass*M0,w.large_mass*M0)
    assert 0.<theta<1.
    return Support((low,low*(high/low)**theta,high),1.,moment)
def resources_audit():
    rows=[]
    for method in ('inter','DME'):
        for kind in ('ends','full','no_low','no_high','no_middle','grid','split'):
            s=fossil(method,kind)
            for driver_value in (-1,0,1):
                f=expit(logit(.735)+driver_value)
                p=s.preset(f)
                for m,q,b in zip(s.kg,s.loc,p):
                    rows.append(dict(method=method,kind=kind,driver=driver_value,theta=q,f=f,kg=m,share=b))
    dest=OUT/'observations'
    dump(dest/'supports.csv',rows)
if __name__=='__main__':resources_audit()