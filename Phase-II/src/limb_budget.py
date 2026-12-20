"""AB. How restrictive is a mass-preserving distal limb?
Change section scaling while paying for extra material from the trunk.
Optional correlated phenotypic expression of the additive variables.
"""
from exact_body import *
from covariance import proxies
from mechanics import shell
from dataclasses import dataclass
from variation import reference
from io_apex import *
from functools import lru_cache
from scipy.special import expit
DIST=np.array([p for p,v in enumerate(TAG) if 'Shank' in v or 'Tarsus' in v])
THIGH=np.array([p for p,v in enumerate(TAG) if 'Thigh' in v])
@lru_cache(maxsize=1)
def thigh_only():
    out=np.zeros(28)
    for j in THIGH:
        side='Right' if TAG[j].startswith('Right') else 'Left'
        hip=seg(side,'Hip');v=seg(side,'Knee')-hip
        P=np.outer(v,v)/np.dot(v,v)
        B=np.eye(3)-P
        centre=np.stack([hip,P@(P0[j]-hip),B@(P0[j]-hip),np.zeros(3)],1)
        out[:8]+=BASE[j]*centre[:2].ravel()
        for a,idx,origin in [(8,[0,1],np.zeros(3)),(18,[0,2],hip)]:
            q=centre[idx].copy()
            q[:,0]-=origin[idx]
            Q=q.T@q
            for k in idx:
                T=np.stack([P[k],B[k]])
                Q[1:3,1:3]+=T@V0[j]@T.T
            out[a:a+10]+=BASE[j]*(np.triu(Q)+np.triu(Q.T,1))[np.triu_indices(4)]
    return out
@dataclass(frozen=True)
class Budget:
    power:float=0. # mass exponent of d, 0 through 5/3
    strain:float=0.
    above:bool=False
    search:float=.35
    travel:float=.77
    proxy:str='diagonal'
    thigh:float=0.
    trunk:float=0.
    equal:bool=True
    muscle:float=1.
    load:float=1.
    def __post_init__(self):
        assert 0<=self.power<=5/3 and 0<=self.strain<=.5
        assert 0<=self.muscle<=1 and 0<=self.load<=1
        assert self.search>=0 and self.travel>=0 and 0<=self.thigh<=1 and 0<=self.trunk<=2
def change(text,old,new):
    if text.count(old)!=1:raise ValueError(old)
    return text.replace(old,new)
def source():
    def read(n):return (ROOT/'src'/n).read_text('utf8')
    exact=read('direct.h')
    exact=change(exact,'const double w=1.-lost*tab[4],wb=w-lost*tab[5],normal=sqrt(w);',
        '''const double *sp=tab+204+2*nq+m->g+9;
    const double factor=pow(d,tab[29]),fund=sp[1],w=1.-lost*tab[4];
    const double e=factor-1.;
    const double change=(tab[35]&&fabs(e)>.25)?copysign(.25+.50*tanh((fabs(e)-.25)*2.),e):e;
    const double wt=tab[35]?w*(1.-fund*sp[0]*change):w*((1.-fund)+fund*(1.+sp[0])/(1.+sp[0]*factor));
    const double wd=tab[35]?w*(1.+change):wt*factor;
    const double raw=w-lost*tab[5],wb=raw-(1.-fund)*w*change*tab[30],normal=sqrt(w);''')
    exact=change(exact,'const double mass[]={t*t,t,wb,w,w,w};','const double mass[]={t*t,t,wb,w,w,wd};')
    exact=change(exact,'normal,sqrt(w/d)','normal,sqrt(wd/d)')
    exact=change(exact,'/(w*normal);','/(wd*sqrt(wd));')
    exact=change(exact,'pow(hip,.35);','pow(hip,tab[32]);')
    exact=change(exact,'*M*cost_move*(.85+.15*leg_motion)','*M*cost_move*pow(hip,.77-tab[33])*(.85+.15*leg_motion)')
    exact=change(exact,'*(1.+tab[23]*hot*hot);','*(1.+tab[23]*hot*hot)*(1.+tab[31]*(tab[34]?over:stress-1.));')
    exact=change(exact,'yaw-=(mx*mx+my*my)/tab[6];','''if(fund>0.){
        const double *q=sp+3;double f=sqrt(wt);
        mx+=wt*linear3(q,1.,f,d)-w*linear3(q,1.,normal,d);
        my+=wt*linear3(q+4,1.,f,d)-w*linear3(q+4,1.,normal,d);
        yaw+=wt*quadratic(q+8,1.,f,d)-w*quadratic(q+8,1.,normal,d);
        swing+=wt*quadratic(q+18,1.,f,d)-w*quadratic(q+18,1.,normal,d);
    }
    yaw-=(mx*mx+my*my)/tab[6];''')
    exact=change(exact,'tab[8]*w);','tab[8]*wt);')
    exact=change(exact,'turn=w*tab[9]','turn=wt*tab[9]')
    exact=change(exact,'accel=w/','accel=wt/')
    exact=change(exact,'r[2*nq+1]=tab[24]*exp(.9*x);','r[2*nq+1]=tab[24]*exp(.9*x)*pow(wb/raw,sp[2]);')
    exact=change(exact,'tab[8]*wt);','tab[8]*w*pow(wt/w,sp[32]));')
    exact=change(exact,'turn=wt*tab[9]','turn=w*pow(wt/w,sp[31])*tab[9]')
    exact=change(exact,'accel=wt/','accel=w*pow(wt/w,sp[31])/')
    base=read('individuals.c')
    lo=base.index('static inline void interpolate(');hi=base.index('API void evaluate_bodies(')
    cohort=read('quantitative.c')
    cohort=change(cohort,'Pair *tmp,Body *child,double *g2){','Pair *tmp,Body *child,double *g2,const double *map){')
    cohort=change(cohort,'weight,sel,next,G1);','weight,sel,next,G1,tab+204+2*Q+g);')
    cohort=change(cohort,'double val[3];','double val[3],raw[3],noise[3];')
    cohort=change(cohort,'val[k]=breeding+sd[k+3]*gauss(rng);','''raw[k]=breeding;noise[k]=sd[k+3]*gauss(rng);
        }
        for(int k=0;k<3;k++){
            val[k]=map[3*k]*raw[0]+map[3*k+1]*raw[1]+map[3*k+2]*raw[2]+noise[k];''')
    return '\n'.join([read('draws.h'),base[:lo],exact,base[hi:],cohort])
@lru_cache(maxsize=2)
def payment(vector):
    txt=source()
    path=WORK/('budget_'+hashlib.sha256(txt.encode()).hexdigest()[:12]+'.c')
    WORK.mkdir(exist_ok=True,parents=True)
    if not path.exists():path.write_bytes(txt.encode())
    sim=C.CDLL(str(cc(vector,path)))
    old=addon(vector).quantitative
    sim.quantitative.argtypes=old.argtypes;sim.quantitative.restype=old.restype
    sim.evaluate_bodies.argtypes=[C.c_void_p]*5;sim.evaluate_bodies.restype=None
    return sim
@lru_cache(maxsize=160)
def expression(key,distal):
    if key=='diagonal':return np.eye(3)
    D=proxies(distal)[key]
    A=reference()[0]
    M=np.linalg.cholesky(D)/A[None,:]
    np.testing.assert_allclose(M@np.diag(A*A)@M.T,D,rtol=0.,atol=5.e-15)
    return M
def charged(a,t,budget,vector=None):
    q=direct(a,t,vector);m=q.m
    M=expression(budget.proxy,a.w.distal)
    m.table=arr(np.r_[m.table,M.ravel(),BASE[DIST].sum()/BASE[THIGH].sum(),budget.thigh,budget.trunk,thigh_only(),budget.muscle,budget.load])
    m.table[29:36]=[budget.power,BASE[DIST].sum()/BASE[3],budget.strain,budget.search,budget.travel,float(budget.above),float(budget.equal)]
    q.dll=m.dll=payment(m.vector)
    if len(m.table)!=204+2*a.n+a.m.G+9+33:raise ArithmeticError('moment layout')
    return q
def true_body(w,y,b,detail=False):
    """Independently repartition the full 25 matrices. No lookup or C moments."""
    x,h,z=y.T
    r=np.exp(x);s=np.exp(x/3)
    v=shell(x,h,z,distal=w.distal,balance=w.balance,tail=w.tail,details=True)
    w0=v['w'];d=v['d']
    mu=v['wt'].copy();centre=v['ctr'].copy();V=v['V'].copy()
    rel=BASE[DIST].sum()/BASE[THIGH].sum()
    ratio=d**b.power
    prox=(1.-b.thigh)+b.thigh*(1.+rel)/(1.+rel*ratio)
    alpha=ratio*prox
    if b.equal:
        e=ratio-1.
        e=np.where(abs(e)>.25,np.sign(e)*(.25+.50*np.tanh(2.*(abs(e)-.25))),e)
        prox=1.-b.thigh*rel*e
        alpha=1.+e
    extra=np.sum(mu[:,DIST],1)*(alpha-1.)
    delta=extra+np.sum(mu[:,THIGH],1)*(prox-1.)
    torso=1.-delta/mu[:,3]
    if torso.min()<=0.:raise ValueError('negative torso')
    def revise(i,base,axis,Q):
        P=np.outer(axis,axis)
        scale=P+np.sqrt(Q)[:,None,None]*(np.eye(3)-P)
        mu[:,i]*=Q
        centre[:,i]=base+np.einsum('ijk,ik->ij',scale,centre[:,i]-base)
        V[:,i]=scale@V[:,i]@scale.swapaxes(-1,-2)
    revise(3,np.zeros((len(x),3)),np.array([1.,0.,0.]),torso)
    for side in ['Right','Left']:
        hip,knee,ank,mtp=[seg(side,j) for j in ['Hip','Knee','Ankle','MTP']]
        aa=(knee-hip)/np.linalg.norm(knee-hip)
        for suffix in ['Prox','Dist']:revise(INDEX[side+'Thigh'+suffix],s[:,None]*hip,aa,prox)
        for sec,a0,a1,t in [('Shank',knee,ank,np.zeros(3)),('Tarsus',ank,mtp,ank-knee)]:
            base=s[:,None]*(a0+(d-1)[:,None]*t)
            axis=(a1-a0)/np.linalg.norm(a1-a0)
            for suffix in ['Prox','Dist']:revise(INDEX[side+sec+suffix],base,axis,alpha)
    assert np.min(mu)>0.
    np.testing.assert_allclose(mu.sum(1),M0*r,atol=3.e-10,rtol=1.e-14)
    cm=np.einsum('ij,ijk->ik',mu,centre)/mu.sum(1)[:,None]
    q=centre-cm[:,None,:]
    yaw=(mu*(q[:,:,:2]**2+np.diagonal(V,axis1=2,axis2=3)[:,:,:2]).sum(2)).sum(1)
    swing=0.
    for side in ['Right','Left']:
        ids=[p for p,k in enumerate(TAG) if k.startswith(side) and any(t in k for t in ['Thigh','Shank','Tarsus','PesDigits'])]
        k=centre[:,ids]-s[:,None,None]*seg(side,'Hip')
        swing=swing+(mu[:,ids]*(k[:,:,0]**2+k[:,:,2]**2+V[:,ids,0,0]+V[:,ids,2,2])).sum(1)
    L=1.-(d-1.)*((seg('Right','MTP')-seg('Right','Knee'))[2]/H0)
    hip=s*H0*L;wd=w0*alpha
    yout=dict(kg=M0*r,bite_N=F0*np.exp(2*h)*s*s,turn_rel=r*w0*prox**b.muscle*I0/yaw,acc_rel=w0*prox**b.muscle/(hip/H0),bend_rel=s*d**2.5/wd**1.5,
        support_rel=(cm[:,0]/C0[0])/(w0*prox**b.load),hip_m=hip,cot_J_kg_m=90.284*(100*hip)**(-.77),swing_rel=swing/base_swing()/r/(hip/H0)**2,
        distal_share=mu[:,DIST].sum(1)/(r*M0),paid_kg=delta,extra_kg=extra,torso_factor=torso,thigh_factor=prox,yaw_kgm2=yaw,swing_kgm2=swing,torso=mu[:,3],min_share=mu.min(1)/(M0*r))
    if detail:yout.update(cm=cm,wt=mu,V=V,ctr=centre)
    return yout
def benchmark(a,t,y,b):
    w=a.w;n=a.n
    x,h,z=y.T
    v=true_body(w,y,b)
    U,V,_=response(w,x,h,z,v)
    L=v['hip_m']/H0/np.exp(x/3.)
    scale=np.exp(x)
    c=w.attack*scale**w.search*L**b.search
    strike=c[:,None]*shifted(t,U[:,None]-a.a0)*shifted(a.s-t,V[:,None]-a.b0)
    use=(1.+(a.masses[None,:]/(w.carry*scale[:,None]))**(3*w.shape))**(-1./(3.*w.shape))
    cost=(1.-w.travel)*scale**w.basal+w.travel*scale*L**(-b.travel)*scale**(-.77/3.)*(.85+.15*v['swing_rel'])
    excess=v['bend_rel']-1.
    cost*=1.+w.support_cost*(v['support_rel']**2-1.)+w.injury*np.maximum(excess,0.)**2
    cost*=(1.+w.heat*np.maximum(0.,scale**(1/3)-1.)**2)*(1.+b.strain*(np.maximum(0.,excess) if b.above else excess))
    return np.column_stack([strike,strike*np.repeat(use,a.m.n,axis=1),cost,w.maxintake*scale**.90*v['torso_factor']**b.trunk,
                             *[v[j] for j in ['bite_N','turn_rel','bend_rel','support_rel','cot_J_kg_m','hip_m']]])
def check():
    from design import envelope
    rng=np.random.default_rng(3586017)
    out=[]
    for j,w in enumerate([BASELINE]+envelope(2,25817892)):
        a=Factorization(basis(w,designs()['log']))
        t=.9*a.bounds('local').upper+.1*a.t
        for b in [Budget(),Budget(5/3,0.,False,0.,0.),Budget(.67,.17,True,.12,.67),Budget(1.,.14,False,.17,.42,'absolute_3',.5,1.),Budget(5/3,thigh=1.),Budget(5/3,thigh=1.,equal=False),Budget(5/3,thigh=.65,trunk=.5,muscle=.2,load=.36),Budget(5/3,trunk=2.)]:
            q=charged(a,t,b)
            low,high=q.m.bounds.T
            import itertools
            y=np.vstack([np.zeros((1,3)),rng.uniform(low,high,(384,3)),np.array(list(itertools.product(*zip(low,high))))])
            true=benchmark(a,t,y,b);val=q.m.evaluate(y)
            er=abs(val/true-1.).max()
            assert er<1.e-11
            if b==Budget():np.testing.assert_allclose(val,a.evaluate(y,t),atol=1.e-10,rtol=1.e-12)
            out.append(dict(world=j,power=b.power,bending=b.strain,n=len(y),max_error=er,min_cost=val[:,2*a.n].min()))
    seed=1345
    q=charged(a,t,Budget());p=direct(a,t)
    rule=Scheme()
    z=q.initial(100,seed,rule)
    seq=forcing(q.m,.735,12)
    m=q.travel(z,seq,[1,6,12],100,1432,rule)
    n=p.travel(z,seq,[1,6,12],100,1432,rule)
    np.testing.assert_array_equal(m.end.additive,n.end.additive)
    np.testing.assert_allclose(m.obs,n.obs,rtol=0.,atol=1.e-10)
    # Individual residuals remain identical for a one-step control.
    u=charged(a,t,Budget(proxy='absolute_2'))
    A=u.travel(z,seq[:1],[1],100,13798,rule)
    B=q.travel(z,seq[:1],[1],100,13798,rule)
    np.testing.assert_array_equal(A.end.additive,B.end.additive)
    g=B.end.additive.sum((2,3))
    pred=B.end.bodies-g+g@expression('absolute_2',w.distal).T
    np.testing.assert_allclose(A.end.bodies,pred,rtol=0.,atol=1.e-12)
    return pd.DataFrame(out)
if __name__=='__main__':
    q=check();print(q.n.sum(),q.max_error.max(),q.min_cost.min())