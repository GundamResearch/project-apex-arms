"""Independent algebraic reduction of the frozen four-form mouth study.
No dependency on the jaw dynamics or whole-body morphology implementations."""
from common import *
from scipy.stats import t as student,qmc
from monitor import Meter
from concurrent.futures import ThreadPoolExecutor
import math
BASE=RES/'microeffect'
OUT=RES/'opening'
STRAINS=np.arange(300,421)*.001
CAPS=np.r_[np.arange(10000,10201)/10000.,1.05,1.10]
cfg=readj(BASE/'protocol.json')
v=np.array(cfg['genes'])
rows=readtab(IN/'Gignac-S1.csv')
f=np.array([float(x['force_N'])for x in rows])
vert=np.array([float(x['vertical_N'])for x in rows])
arms=np.array([float(x['arm_cm'])*.01 for x in rows])
length=np.array([float(x['length_cm'])*.01 for x in rows])
work=np.minimum(vert,f)*arms
coeff=work/f/length
T0=2*sum(arms*vert)
parts=readj(IN/'reference_body.json')
N_GRAV=9.81*sum(a['mass']*(a['pos'][0]-2.5)for a in parts['parts']if a['name']in ['upper','lower','neck'])
U2=.5*parts['whole_mass']-sum([readj(RES/'reference.json')['bite']['reconstructed_jaw_muscle_kg_if_rho1056'],62.,370.,4.,825.,625.,28.,12.])
MAX_EXT=.20*300000*(.48*62+.026*U2)/(1060*.30)
assert MAX_EXT*.85**2>N_GRAV*1.05>0 and abs(T0-16262.084)<1.e-8
assert np.array_equal(np.flatnonzero(v[-1]!=v[0]),[23,24,25,26])
assert v[3,24]>=1 and v[3,23]>=1
# The independent implementation reads the frozen inputs. A digest checks every regenerated block.
with np.load(RES/'joint_check/jaw_forces.npz')as zz:order=zz['variables'].tolist()
bounds=dict(gape_m=(.19,.37),external_share=(.04,.15),strength=(.85,1.15),neck_scale=(.85,1.15),
  adductor_scale=(.9,1.1),skull_scale=(.85,1.15),tooth_scale=(.85,1.15),fiber_factor=(.76,1.08),
  peak_strain=(.12,.24),curvature=(1.25,2.45),arm_h_weight=(.15,.85),length_h_weight=(.15,.85),
  neck_gravity_factor=(.95,1.05))
def probability(e,a):
    b=2*max(coeff)*a/e
    inv=lambda t:np.clip(1.9*np.sin(t/b),.19,.37)
    F=lambda x:x*np.arcsin(x/1.9)+np.sqrt(1.9**2-x*x)
    p=inv(.76);q=inv(1.08)
    return ((p-.19)+((q-p)*1.08-b*(F(q)-F(p)))/.32)/.18
pr=probability(STRAINS,1.)
pt=probability(STRAINS,v[-1,23])
pc=pt/pr
def block(seed):
    a,b=np.array([bounds[k]for k in order]).T
    p=a+qmc.Sobol(13,scramble=True,seed=seed).random_base2(13)*(b-a)
    with np.load(BASE/(str(seed)+'.npz'))as prior:
        assert hashlib.sha256(p.tobytes()).hexdigest()==prior['parameters_sha256'].item()
        saved=prior['force_ratio'];opened=prior['open']
    (gap,share,s,n,ad,sk,to,ff,peak,curv,_,_,weight)=[p[:,order.index(k)]for k in bounds]
    z0=2*np.arcsin(gap/1.9)*max(coeff)/ff
    def force(arm,dist,n_tooth,frac,rate):
        theta=2*np.arcsin(gap/(2*dist));omega=rate/np.sqrt(dist**2-.25*gap*gap)
        total=0.
        for M,C in zip(work,coeff):
            stretch=C*arm/ff
            fl=1.-curv*(theta*stretch-peak)**2
            k=omega*stretch
            assert fl.min()>0 and k.max()<10.
            total=total+M*fl*(10.-k)/(10.+4.*k)
        tooth=(frac*12./n_tooth)**(2./3.)
        return np.minimum.reduce((total*2*arm*s*ad/(ff*dist),(MAX_EXT*s*n-N_GRAV*weight)/((1.30+dist)*share),
            1.32*T0*((1.-.09*frac)/.91)*sk/dist,1.32*T0/.95*tooth*to))
    ratio=[];maximum=0.;evaluations=0
    for j,x in enumerate(v):
        arm,row,count,frac=x[23:27];l=.95*(1.+row)*.5
        # Deduplicate the mathematically equivalent task definitions.
        states=[[force(arm,d,count,frac,r)for r in [0.,1.]]for d in np.unique([.95,l])]
        evaluations+=sum(len(c)for c in states)*len(p)
        if j==0:refer=states[0]
        worst=np.min(np.array(states)/np.array(refer),axis=(0,1));ratio.append(worst)
        ok=z0*arm<=.36;assert np.array_equal(ok,opened[j])
        exact=np.where(ok,worst,0.)
        maximum=max(maximum,float(np.max(abs(exact[opened[0]]-saved[j,opened[0]]))))
    assert maximum<1.e-10
    score=ratio[-1]/max(1.,(v[-1,26]*12./v[-1,25])**(2./3.))
    z1=z0*v[-1,23]
    rerank=np.argsort(z1);yy=score[rerank];x=z1[rerank];index=np.searchsorted(x,STRAINS,side='right')
    hist0=np.zeros((len(STRAINS)+1,len(CAPS)+1),dtype=np.int64);hist1=np.zeros_like(hist0,dtype=float)
    i=np.searchsorted(STRAINS,x,side='left');j=np.searchsorted(CAPS,yy,side='left')
    np.add.at(hist0,(i,j),1);np.add.at(hist1,(i,j),yy)
    N=hist0[:-1,:-1].cumsum(0).cumsum(1);S=hist1[:-1,:-1].cumsum(0).cumsum(1)
    A=S+(index[:,None]-N)*CAPS[None,:]
    valid=np.searchsorted(np.sort(z0),STRAINS,side='right')
    # Raw and conditional-probability adjusted means, each with its own denominator.
    J=A/valid[:,None];K=A/index[:,None]*pc[:,None]
    for r,c in [(0,36),(40,100),(60,202),(84,178),(120,199)]:
        t=z0<=STRAINS[r];w=z1<=STRAINS[r];dest=np.minimum(CAPS[c],score[w])
        assert abs(J[r,c]-dest.sum()/t.sum())<1.e-12 and abs(K[r,c]-dest.mean()*pc[r])<1.e-12
    return maximum,J,K,valid,index,evaluations
def main():
    now=time.perf_counter();OUT.mkdir(exist_ok=True)
    plan=dict(code=sha(Path(__file__)),notes=sha(ROOT/'docs/开口边界.md'),source=sha(BASE/'summary.json'),limits=[len(STRAINS),len(CAPS)],seeds=cfg['seeds'])
    if (OUT/'protocol.json').exists():assert plan==readj(OUT/'protocol.json')
    else:writej(OUT/'protocol.json',plan);checkpoint('opening_lock',sha=sha(OUT/'protocol.json'))
    with Meter('opening',.25)as m,ThreadPoolExecutor(3)as pool:
        m.stage='closed_form'
        q=list(pool.map(block,cfg['seeds']))
        err,J,K,A,B,ev=map(np.array,zip(*q))
        df=len(K)-1
        R=J.mean(0);M=K.mean(0)
        d=K.std(0,ddof=1)/np.sqrt(df+1)*student.ppf(.975,df)
        assert abs(R[60,-1]-readj(BASE/'summary.json')['main']['mean'])<1.e-12
        store=dict(strain=STRAINS,cap=CAPS,h0=pr,t2=pt,probability=pc,matches=A,solvable=B,
                   raw=R,adjusted=M,margin=d,above=np.sum(K>1.,axis=0).astype('u2'),block_raw=J[:,:,[-1,100]],block_conditional=K[:,:,[-1,100]])
        np.savez_compressed(OUT/'matrix.npz',**store)
    records=[]
    for i,e in enumerate(STRAINS):
        for j,c in enumerate(CAPS):
            records.append(dict(strain=e,cap=c,eligible=sum(A[:,i]),both=sum(B[:,i]),H0=pr[i],T2=pt[i],survive=pc[i],
                raw=R[i,j],adjusted=M[i,j],lo=M[i,j]-d[i,j],hi=M[i,j]+d[i,j],above=int(sum(K[:,i,j]>1.))))
    table(OUT/'response.csv',records)
    cross=np.flatnonzero((M[:-1,-1]<1)&(M[1:,-1]>=1))
    main=records[60*len(CAPS)+len(CAPS)-1];assert main['strain']==.36 and main['cap']==1.10
    out=dict(cells=len(records),source_points=len(cfg['seeds'])*8192,ratio_checks=4*int(A[:,60].sum()),reduced_evaluations=ev.sum(),
       max_abs=err.max(),main=main,critical_muscle=rows[np.argmax(coeff)]['name'],coeff=max(coeff),H0_grav=N_GRAV,H0_ext=MAX_EXT,
       crossings=[[STRAINS[i],STRAINS[i+1]]for i in cross],seconds=time.perf_counter()-now)
    writej(OUT/'summary.json',out);print(out);checkpoint('opening',**out)
if __name__=='__main__':main()
