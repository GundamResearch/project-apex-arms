"""External jaw audit. A force-consistent 8-pair virtual-work calculation.
Reuses resource geometry and reserve ceilings but never the surrogate's bite equations.
The assumptions are sensitivity scenarios, not measured architecture or a joint reconstruction.
"""
from prototypes import designs
from challenges import animals
from design import *
from model import geom,evaluate
from scipy.stats import qmc
OUT=RES/'jaw_audit'
rows=readtab(IN/'Gignac-S1.csv')
get=lambda k:np.array([float(r[k]) for r in rows])
T=get('force_N');V=get('vertical_N');R0=get('arm_cm')*.01;L=get('length_cm')*.01
r=R0*np.minimum(V/T,1.)
T0=2*V@R0;Tcap=2*T@r
assert abs(T0-16262.084)<1.e-8 and len(T)==8
CASES={'M5':'same relative fifth maxillary tooth','hinge095':'virtual constant 0.95 m hinge lever','hip475':'same absolute nominal 4.75 m from hip'}
SEEDS=[82261,82262,82263,82264]
BANDS={'gape_m':(.19,.37),'external_share':(.04,.15),'strength':(.85,1.15),
       'neck_scale':(.85,1.15),'adductor_scale':(.9,1.10),'skull_scale':(.85,1.15),'tooth_scale':(.85,1.15),
       'fiber_factor':(.76,1.08),'peak_strain':(.12,.24),'curvature':(1.25,2.45),'arm_h_weight':(.15,.85),'length_h_weight':(.15,.85),
       'neck_gravity_factor':(.95,1.05)}
BASE={'gape_m':.26,'external_share':.08,'strength':1.,'neck_scale':1.,'adductor_scale':1.,'skull_scale':1.,'tooth_scale':1.,
      'fiber_factor':1.,'peak_strain':.18,'curvature':1.85,'arm_h_weight':.60,'length_h_weight':.50,'neck_gravity_factor':1.}
KINDS=('muscle','neck','skull','tooth')
def geometry(a):
    gg=geom(a)
    s,h,hw,n,l=a[:5]; assert s==1.
    mu,b,H,W=gg['muscle_ratio'],gg['bone_ratio'],gg['dz'],gg['wy']
    # Independent gravitational moment: sum about x_shoulder, at the bind pose.
    gravity=g*sum(gg['group_kg'][i]*(gg['groups'][i][0]-2.5*l) for i in range(2))
    ext=300000*(.48*U[1]*mu[1]+.026*U[2]*mu[2])/(1060*.30*n)*(.20*W[1])
    skull=1.32*T0*b[0]*(1-.09*a[26])/.91*H[0]/h
    radius=(b[0]*a[26]*12/a[25])**(1/3)
    tooth=1.32*T0/.95*radius**2
    return dict(h=h,d=H[0],width=W[0],n=n,hinge=2.5*l+1.30*n,mu=mu[0],grav=gravity,ext=ext,skull=skull,tooth=tooth,
                dist=.95*h*(.5+.5*a[24]),post=.67*h*a[24],tip=1.30*h,lev=a[23],radius=radius)
def solve(j,task,par,mode='mixed',speed=0.):
    # To retain the documented muscle volumes under a different estimated fiber
    # fraction, rescale PCSA and the normalized excursion in opposite directions.
    p=par;h=j['h'];d=j['d'];q=lambda a:np.asarray(a)[...,None]
    length=(h**p['length_h_weight'])*(d**(1-p['length_h_weight']))*p['fiber_factor']
    arm=j['lev']*(h*p['arm_h_weight']+d*(1-p['arm_h_weight']))
    lever={'M5':j['dist'],'hinge095':.95,'hip475':4.75-j['hinge']}[task]
    assert j['post']<=lever<=j['tip']
    theta=2*np.arcsin(p['gape_m']/(2*lever))
    # Vertical force ratio times the sheet's in-lever is the effective moment arm.
    # In the affine alternative the line is transformed in the sagittal plane:
    # vector length ratio dL=|A u|, perpendicular distance ratio det(A)/dL.
    if mode=='mixed':
        Li=L*q(length);ri=r*q(arm)
    elif mode=='affine':
        c=r/R0;dl=np.sqrt(h*h*(1-c*c)+d*d*c*c)
        Li=L*dl*q(p['fiber_factor']);ri=r*(h*d/dl)*j['lev']
    elif mode=='iso':
        Li=L*q(p['fiber_factor']);ri=r*j['lev']
    else:raise ValueError(mode)
    contract=T*j['mu']*(L/Li)*q(p['strength']*p['adductor_scale'])
    strain=ri*q(theta)/Li
    fl=np.maximum(0.,1.-q(p['curvature'])*(strain-q(p['peak_strain']))**2)
    # Optional shortening challenge at fixed closing speed m/s. 10 optimum lengths
    # per second and a/F0=.25 are sensitivity inputs, not estimates for Stan.
    omega=speed/(lever*np.cos(theta/2))
    v=ri*q(omega)/(10*Li)
    fv=np.maximum(0.,(1.-v)/(1.+4*v))
    tau=2*ri*contract*fl*fv
    unconstrained=tau.sum(-1)/lever
    arm_ext=1.30*j['n']+lever
    ext=j['ext']*p['strength']*p['neck_scale']
    surplus=ext-j['grav']*p['neck_gravity_factor']
    neck=np.maximum(0.,surplus)/(arm_ext*p['external_share'])
    skull=j['skull']/lever*p['skull_scale']
    tooth=j['tooth']*p['tooth_scale']
    limits=np.stack(np.broadcast_arrays(unconstrained,neck,skull,tooth))
    out=limits.min(0)
    return dict(out=out,lim=limits.argmin(0),limits=limits,tau=tau,unc=unconstrained,angle=theta,lever=lever,
                strain=strain,critical_share=surplus/(arm_ext*unconstrained),
                pressure=out/(108.692*j['radius']**2),raw_open=strain.max(-1)<=.36)
def nominal(cases):
    scenarios=[];details=[]
    for name,a in cases.items():
        q=evaluate(a,detail=True);j=geometry(a)
        assert abs(j['dist']-q['out5'])<1e-12 and abs(j['ext']-q['neck_torque'])<1e-8
        assert abs(j['skull']/q['out5']-q['cranium_margin']*q['bite'])<1e-7
        assert abs(j['tooth']-q['crown_margin']*q['bite'])<1e-7
        for mode in ['mixed','affine','iso']:
            for task in CASES:
                for gap in [.26,.35]:
                    for speed in [0.,1.]:
                        d=solve(j,task,{**BASE,'gape_m':gap},mode,speed)
                        scenarios.append(dict(id=name,mode=mode,task=task,gap_m=gap,closing_mps=speed,lever_m=d['lever'],theta_rad=d['angle'],
                                    unconstrained_N=d['unc'],capped_N=d['out'],limit=KINDS[d['lim']],neck_N=d['limits'][1],skull_N=d['limits'][2],
                                    tooth_N=d['limits'][3],max_strain=d['strain'].max(),strain_ok=bool(d['raw_open']),external_share_max=d['critical_share'],
                                    pressure_MPa=d['pressure'],nominal_proxy_N=q['bite']))
                        if task=='M5' and mode=='mixed' and gap==.26 and speed==0:
                            for i,row in enumerate(rows):
                                details.append(dict(id=name,muscle=row['name'],scaled_moment_pair_Nm=d['tau'][i],strain=d['strain'][i],
                                      fraction=d['tau'][i]/d['tau'].sum(),nominal_arm_eff_m=r[i],vertical_clip_N=max(V[i]-T[i],0.)))
    baseline={(r['mode'],r['task'],r['gap_m'],r['closing_mps']):r for r in scenarios if r['id']=='Stan'}
    for v in scenarios:
        ref=baseline[(v['mode'],v['task'],v['gap_m'],v['closing_mps'])]
        v['relative_pct']=100*(v['capped_N']/ref['capped_N']-1)
    table(OUT/'tasks.csv',scenarios);table(OUT/'contributions.csv',details)
    return scenarios
def uncertain(cases):
    summary=[];audit=[];stored={}
    keys=list(BANDS);b=np.array(list(BANDS.values()))
    unit=np.vstack([qmc.Sobol(len(keys),scramble=True,seed=s).random_base2(12) for s in SEEDS])
    pars=unit*(b[:,1]-b[:,0])+b[:,0]
    p0={key:vec for key,vec in zip(keys,pars.T)}
    for mode in ['mixed','affine','iso']:
        for task in CASES:
            for name in ['Stan','C1','C2','C3']:
                j=geometry(cases[name])
                d=solve(j,task,p0,mode)
                ok=d['raw_open']&(d['out']>0)
                if name=='Stan':
                    ref=d;keep=ok
                joint=ok&keep
                den=np.maximum(ref['out'],1.e-12)
                ratio=d['out']/den
                deltapct=100*(ratio-1.)
                # Jointly feasible cases and a second count with infeasible designs penalized.
                seeds=[(ratio[z][joint[z]]>1.05).mean() for z in np.array_split(np.arange(len(joint)),len(SEEDS))]
                x=deltapct[joint]; y=d['out'][joint]
                v=dict(mode=mode,task=task,id=name,n=len(unit),valid=int(ok.sum()),ref_valid=int(keep.sum()),joint=int(joint.sum()),
                      share_gt5_joint=np.mean(ratio[joint]>1.05),share_gt5_per_valid_ref=np.mean((ratio[keep]>1.05)&ok[keep]),
                      share_loss_joint=np.mean(ratio[joint]<1.),share_neck_joint=np.mean(d['lim'][joint]==1),
                      share_weak_joint=np.mean(d['lim'][joint]==0),seed_min=min(seeds),seed_max=max(seeds))
                for q in [5,50,95]:v[f'delta_{q}_pct']=np.percentile(x,q);v[f'N_{q}']=np.percentile(y,q)
                summary.append(v)
                tag=mode+'_'+task+'_'+name
                stored[tag]=np.c_[d['out'],d['unc'],d['lim'],ok].astype('f4')
                if name=='Stan':continue
                for key in ['external_share','gape_m','neck_scale','arm_h_weight','length_h_weight']:
                    buckets=np.array_split(np.argsort(p0[key]),4)
                    for u,ids in enumerate(buckets):
                        k=ids[joint[ids]]
                        audit.append(dict(mode=mode,task=task,id=name,key=key,quartile=u+1,n_joint=len(k),lo=p0[key][ids].min(),hi=p0[key][ids].max(),
                                  median_delta_pct=np.median(deltapct[k]),share_gt5=np.mean(ratio[k]>1.05)))
    table(OUT/'sensitivity.csv',summary);table(OUT/'quartiles.csv',audit)
    np.savez_compressed(OUT/'paired.npz',inputs=pars,columns=keys,fields=['output_N','uncapped_N','lim_index','valid'],**stored)
    return summary
def main():
    OUT.mkdir(exist_ok=True);start=time.perf_counter()
    cases={n:a for n,(a,o) in {**animals(),**designs()}.items()}
    nominal_rows=nominal(cases);summ=uncertain(cases)
    n=sum(r['n'] for r in summ)
    meta=dict(n_conditions=len(nominal_rows),paired_evals=n,draws=16384,inputs=BANDS,nominal=BASE,tasks=CASES,seeds=SEEDS,
         limiter_order=KINDS,torque_Nm=T0,clipped_Nm=Tcap,clip_change_pct=100*(Tcap/T0-1),
         comments='Uniform computational perturbations shared by all morphologies. Fractions are region coverage, not probabilities in nature.',
         wall_s=time.perf_counter()-start)
    writej(OUT/'protocol.json',meta);checkpoint('jaw-audit',n_nominal=len(nominal_rows),n_paired=n,seconds=meta['wall_s'])
    for a in nominal_rows:
        if a['gap_m']==.26 and a['closing_mps']==0 and a['mode']=='mixed' and a['id'] not in ['F20','A20']:
            print(a['id'],a['task'],'%.1f N, %+.2f%%, %s, %.4f'%(a['capped_N'],a['relative_pct'],a['limit'],a['external_share_max']))
    for a in summ:
        if a['id']!='Stan' and a['mode']=='mixed':
            print(a['id'],a['task'],'n=%s 5/50/95 %+5.1f %+5.1f %+5.1f  gt5=%.3f refscore=%.3f'%(a['joint'],a['delta_5_pct'],a['delta_50_pct'],a['delta_95_pct'],a['share_gt5_joint'],a['share_gt5_per_valid_ref']))
if __name__=='__main__':main()