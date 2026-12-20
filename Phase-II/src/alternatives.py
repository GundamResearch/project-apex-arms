"""Decompose the replacement intervention. Turn resource moments and initial
conditions independently. All data here are assumptions used for sensitivity.
"""
from ensembles import *
from scipy.special import expit,logit,softmax
from scipy.optimize import brentq,root
from functools import lru_cache
import dataclasses
# Conditional range intentionally wide. Each varies one convention or a named bundle.
MESH=Box(32,14,12,12,-2.75,1.25,.48,.32)
WIDE=Box(28,14,14,8,-3.25,1.60,.58,.38)
TIGHT=Box(24,12,12,8,-1.75,.75,.30,.20)
XREFINE=Box(48,10,10,8,-2.75,1.25,.48,.32)
def scenarios():
    return dict(
        reference={},
        refine=dict(box=MESH),
        refine_x=dict(box=XREFINE),
        float32=dict(box=STANDARD,wide=False),
        broad=dict(box=WIDE),
        narrow=dict(box=TIGHT),
        matched_start=dict(start='each'),
        long_pre=dict(pre=1600),
        long_const=dict(constant=4800),
        smaller_founders=dict(start='small'),
        larger_founders=dict(start='large'),
        less_variation=dict(start='tight'),
        weak_pulse=dict(amp=.35),
        intense_pulse=dict(amp=1.5),
        half_duration=dict(L=35),
        long_duration=dict(L=140),
        probit=dict(world='probit'),
        soft_minimum=dict(world='minimum'),
        both_channels=dict(armour='both'),
        threshold_defence=dict(armour='bias'),
        near_sizes=dict(world='near'),
        far_sizes=dict(world='far'),
        slow_variation=dict(world='slow'),
        fast_variation=dict(world='fast'),
        zero_prey_change=dict(world='fixed'),
        fast_prey_change=dict(world='preyfast'),
        no_inflow=dict(world='closed'),
        weak_selection=dict(world='weak'),
        fixed_shape=dict(world='fixedshape',box=Box(24,11,11,8,-2.75,1.25,.48,.32)),
        dynamic_penalty=dict(world='guard'),
        thermal_penalty=dict(world='hot'),
        no_turning=dict(world='noturn'),
        no_biting=dict(world='nobite'),
        small_prey_5=dict(bins=5),
        many_sizes_21=dict(bins=21),
        equal_reference_energy=dict(channel='energy'),
        equal_head_count=dict(channel='count'),
        uniform_renewal=dict(world='uniform'),
        no_tilt_transfer=dict(world='bodylocked'),
    )
def mapped(w,opt):
    if not opt:return w
    change={
       'probit':dict(response=4),'minimum':dict(response=5),
       'near':dict(agile_mass=.24,large_mass=.67),'far':dict(agile_mass=.07,large_mass=1.45),
       'slow':dict(sx=w.sx*.5,sh=w.sh*.5,sz=w.sz*.5),'fast':dict(sx=w.sx*1.7,sh=w.sh*1.7,sz=w.sz*1.7),
       'fixed':dict(defence=0.,sd=0.,cost=0.),'preyfast':dict(sd=w.sd*2.),
       'closed':dict(immigration=0.),'weak':dict(selection=.45),
       'fixedshape':dict(sh=0.,sz=0.),'guard':dict(injury=1.,support_cost=.55),
       'hot':dict(heat=3.),'noturn':dict(turnslope=0.),'nobite':dict(biteslope=0.),
       'uniform':dict(renewalS=1.,renewalL=1.),
       'bodylocked':dict(distal=0.,tail=0.,balance=1.,exp_bite=2/3,turn_gain=1.,head_eff=1.),
    }[opt]
    return replace(w,**change)
QSTYLES=('ends','log','arithmetic','minus12','plus6','plus12','plus24','notch','middle')
@lru_cache(maxsize=16384)
def shape_target(n,f,style):
    # Size coordinate is linear on the ln mass scale.
    u=np.linspace(0.,1.,n)
    if style=='ends':return np.array([1-f,f])
    def mean_fit(phi):
        a=brentq(lambda q:(u@softmax(phi+q*u))-f,-1000.,1000.,xtol=2.e-13)
        return softmax(phi+a*u)
    if style in ('log','minus12','plus6','plus12','plus24'):
        c={'log':0.,'minus12':-12.,'plus6':6.,'plus12':12.,'plus24':24.}[style]
        return mean_fit(c*(u-.5)**2)
    # Distort local probability of an intermediate resource, while preserving mean AND variance.
    assert style in ('notch','middle')
    base=mean_fit(0.*u)
    H=np.stack([u,u*u],axis=1)
    G=H-base@H
    chol=np.linalg.cholesky(G.T@(G*base[:,None]))
    G=G@np.linalg.inv(chol.T)
    tilt=(3 if style=='middle' else -3)*np.exp(-.5*((u-.5)/.14)**2)
    K=np.log(base)+tilt
    def p(k):return softmax(K+G@k)
    def jac(k):
        a=p(k);z=a@G
        return (G.T*a)@G-z[:,None]*z[None,:]
    a=root(lambda k:p(k)@G,[0.,0.],jac=jac,tol=1e-11)
    result=p(a.x)
    if max(abs(result@H-base@H))>2e-10:
        from scipy.optimize import least_squares
        v=least_squares(lambda k:p(k)@G,[0.,0.],jac=jac,xtol=1e-14,ftol=1e-14,gtol=1e-14)
        result=p(v.x)
    if max(abs(result@H-base@H))>2e-10:raise ArithmeticError((f,style,a.message))
    return result
def reference_energy(m):
    # Potential intake before interference for an exact x=h=z=0 reference
    # at the source defence distribution. Capacity adjustment changes total K.
    from mechanics import metrics
    w=m.w
    v=metrics(0.,0.,0.,distal=w.distal,balance=w.balance,tail=w.tail)
    x=np.array([0.])
    k,use,mm=resources(w,m.food,x,x,x,m.d,v)
    return ((k.reshape(m.G,-1)@m.src)*use.ravel())
def table(m,f,amp,style,channel=None):
    z=schedules(m,f,amp)
    if style in QSTYLES[3:]:
        fr=expit(logit(np.asarray(f))[None,:]+np.array([0.,-amp,amp])[:,None])
        z=np.stack([shape_target(m.G,float(a),style)*m.w.stock for a in fr.ravel()]).reshape(*fr.shape,m.G)
    if channel and m.G>2:
        c=reference_energy(m) if channel=='energy' else 1/m.masses
        ref=np.array([[driver(m.w,t) for t in logit(np.asarray(f))-logit(m.w.heavy)+v] for v in [0.,-amp,amp]])
        scale=(ref@c[[0,-1]])/(z@c)
        z=z*scale[...,None]
    return z
def base_pop(m,z,start,shape,tag):
    # Different control choices for the founding biomass distribution.
    if start=='small':s=m.initial(means=(-.75,0.,0.))
    elif start=='large':s=m.initial(means=(.50,0.,0.))
    elif start=='tight':s=m.initial(std=(.035,.018,.012))
    else:s=m.initial()
    if shape=='fixedshape':
        q=s.P.reshape(m.box.shape()).sum((1,2))
        p=np.zeros(m.box.shape())
        p[:,m.box.nh//2,m.box.nz//2]=q
        s=State(p.ravel(),s.R)
    if tag in QSTYLES[3:]:
        s=State(s.P,.78*m.w.stock*shape_target(m.G,m.w.heavy,tag)[:,None]*m.src[None,:])
    a=np.repeat(np.r_[s.P,s.R.ravel()][None,:],z.shape[1],axis=0)
    if start=='each':
        a[:,m.N:]=(.78*z[0,:,:,None]*m.src[None,None,:]).reshape(len(a),-1)
    return a
def all_moments():
    rows=[]
    for j in ('ends','log','minus12','plus6','plus12','plus24','notch','middle'):
        for f in FGRID:
            for a in (0.,-1.,1.):
                v=expit(logit(f)+a)
                p=shape_target(11,float(v),j)
                u=np.linspace(0.,1.,len(p))
                assert abs(u@p-v)<1.e-9
                rows.append(dict(shape=j,f=f,shift=a,mean=u@p,var=((u-v)**2)@p,third=((u-v)**3)@p,kurt=((u-v)**4)@p,
                    middle=p[abs(u-.5)<.16].sum(),effective_number=np.exp(-(p@np.log(p))),
                    **{f'q_{i}':p[round(i*(len(p)-1)/10)] if len(p)>2 or i in (0,10) else 0 for i in range(11)}))
    return rows
