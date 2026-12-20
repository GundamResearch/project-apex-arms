"""Structural challenges to an abrupt change: heritability, time ordering, prey shape."""
from individual import *
from scipy.special import logit
from concurrent.futures import ProcessPoolExecutor
import pandas as pd,time,sys
R=OUT/'turnover'
SEED=644408
MAIN=.735
TABLE=(33,17,17)
@dataclass(frozen=True)
class Rule(Inheritance):
    convention:str='additive'
    def scatter(self,w):
        a=super().scatter(w)
        if self.convention=='matched':
            # For an unselected Gaussian and ideal rank correlation rho,
            # the variance after averaging and adding this SD is constant.
            a[0]*=np.sqrt(1.-self.rho)
        elif self.convention=='scale_segregation':
            a[0]=np.sqrt((self.mutation*w.sx)**2+(1-self.rho)*(self.segregation*.12)**2/2)
        elif self.convention!='additive':raise ValueError
        return a
def rank(rho,kind='additive'):
    return Rule('rank' if rho else 'average',rho=rho,segregation=1.,convention=kind)
def forcing(length,amp,profile='instant',width=0):
    L=length
    if profile=='cycles':
        if not width or L%width:raise ValueError
        t=L//width
        s=np.tile(np.r_[-np.ones(t),np.ones(t)],width)
    else:
        h=-np.ones(L)
        if width:
            assert 0<width<=L
            h[-width:]=-(np.arange(width,dtype=float)[::-1]+.5)/width
        if profile=='edge':h=h[::-1]
        s=np.r_[h,-h[::-1]]
    s=amp*s
    np.testing.assert_allclose(s,-s[::-1])
    return s
def schedule(sim,f=MAIN,length=70,amp=1.,profile='instant',width=0,pre=100,h=160):
    signal=forcing(length,amp,profile,width)
    u=np.r_[signal,np.zeros(h)]
    c=logit(f)-logit(sim.w.heavy)
    def vals(v):
        if len(v)==0:return np.empty((0,sim.m.G))
        a,i=np.unique(v,return_inverse=True)
        return np.stack([sim.m.K(c+t) for t in a])[i]
    return vals(np.zeros(pre)),vals(-u),vals(u)
def design():
    def cfg(layer,value,rule='clone',**kw):
        if isinstance(rule,str):
            model=MODELS[rule]
            model=Rule(**asdict(model))
            label=rule
        else:
            model=rule;label=dict(rank='rank',clone='clone',average='midparent',mosaic='mosaic')[rule.kind]
        return dict(layer=layer,value=value,rule=label,model=model,**kw)
    for r in [0,.2,.4,.5,.6,.7,.75,.8,.85,.90,.95,.975,.99]:
        for c in ['additive','scale_segregation','matched']:
            yield cfg('assortment',r,rank(r,c),reps=512)
    for r in ['clone','midparent','assorted','mosaic']:
        for f in [.50,.55,.60,.625,.65,.675,.70,.715,.72,.725,.73,.735,.74,.745,.75,.755,.76,.765,.77,.775,.78,.79,.80,.825,.85,.90,.95]:
            yield cfg('opportunity',f,r,f=f)
        for a in [.25,.50,.75,1.,1.25,1.50,1.75]:
            yield cfg('amplitude',a,r,amp=a)
        for L in [10,20,35,50,60,70,80,100,140,210,280]:
            yield cfg('duration',L,r,length=L)
        for n in [1,2,5,7,10,14,35,70]:
            yield cfg('cycles',n,r,profile='cycles',width=n)
        for width in [5,10,20,35,50,70]:
            for profile in ('bridge','edge'):
                yield cfg('ramp_'+profile,width,r,profile=profile,width=width)
        for t in [0,20,50,100,200,400,800]:
            yield cfg('preparation',t,r,pre=t)
        for k in [25,50,100,200,500]:
            yield cfg('density',k,r,scale=k)
        for k in ['log','linear']:
            for v in [.05,.10,.20,.25,.35,.50,.75,1.]:
                yield cfg('replacement_'+k,v,r,food=Food(11,v,k))
    for k in ['clone','midparent','assorted','mosaic']:
        for nx in (25,33,49,65):
            yield cfg('lookup',nx,k,shape=(nx,(nx+1)//2,(nx+1)//2),reps=1024)
        for nd in (4,8,16,24):
            yield cfg('defence',nd,k,defence=nd,reps=512)
    for r in ['clone','midparent','assorted']:
        for k in (1.,.75,.50,.25,0.):
            yield cfg('mutation',k,replace(Rule(**asdict(MODELS[r])),mutation=k))
@lru_cache(maxsize=1)
def simulator(shape,food,nd):
    return Individuals(BASELINE,food,shape,replace(COARSE,nd=nd))
def run_trial(sim,course,scale,rule,token,length):
    def seed(j):return make_seed(SEED,*token,j)
    z=sim.initial(scale,seed(0))
    pre=course[0]
    if len(pre):
        p=sim.travel(z,pre,[len(pre)],scale,seed(1),rule)
        state=p.end;ncycle=len(pre) if p.extinct<0 else p.extinct
        work=p.work
    else:
        state=z;ncycle=work=0
    arms=[]
    n0=len(state.bodies);L=length
    for i in (1,2):
        q=sim.travel(state,course[i],[L,2*L,2*L+160],scale,seed(i+1),rule)
        loss=q.extinct
        work+=q.work
        ncycle+=len(course[i]) if loss<0 else loss
        v=[loss,q.min_N]
        for row in q.obs:v.extend(row[[0,1,2,3,4,5,6,9]])
        arms.extend(v)
    return np.array([n0,ncycle,work,*arms])
def one(args):
    idx,d=args
    dest=R/f'case_{idx:04d}.npz'
    info=dest.with_suffix('.json')
    if info.exists() and dest.exists() and get(info)['sha256']==sha(dest):return
    t0=time.perf_counter()
    s=d.get('shape',TABLE);nd=d.get('defence',8)
    food=d.get('food',Food())
    v=simulator(s,food,nd);scale=d.get('scale',100)
    meta=dict(f=d.get('f',MAIN),length=d.get('length',70),amp=d.get('amp',1.),profile=d.get('profile','instant'),width=d.get('width',0),pre=d.get('pre',100))
    course=schedule(v,**meta)
    rule=d['model'];n=d.get('reps',256)
    trial0=tuple([idx])
    x=np.stack([run_trial(v,course,scale,rule,(*trial0,i),meta['length']) for i in range(n)])
    with dest.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,data=x,first=course[1],second=course[2])
    dest.with_suffix('.tmp').replace(dest)
    record=dict(id=idx,layer=d['layer'],value=d['value'],rule=d['rule'],inheritance=asdict(rule),shape=s,food=asdict(food),defence=nd,scale=scale,n=n,**meta,work=int(x[:,2].sum()),cycles=int(x[:,1].sum()),sha256=sha(dest),completed=utc(),duration=time.perf_counter()-t0)
    put(info,record)
def run():
    start=time.perf_counter()
    plan=list(enumerate(design()))
    lib(has_simd())
    R.mkdir(exist_ok=True,parents=True)
    cols=['N0','cycles','work']+[f'{a}_{q}' for a in ('early','late') for q in ['loss','minimum']+[f'{name}_{t}' for t in ('switch','join','late') for name in ['N','x','sd','h','z','small','ratio','edge']]]
    put(R/'protocol.json',dict(cases=len(plan),seed=SEED,columns=cols,post=160))
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',10))) as pool:
        for j,y in enumerate(pool.map(one,plan)):
            if j%10==0 or j==len(plan)-1:print(j+1,len(plan),round(time.perf_counter()-start,1),flush=True)
def score():
    cols=get(R/'protocol.json')['columns']
    rows=[]
    for i,d in enumerate(design()):
        src=R/f'case_{i:04d}.npz';meta=get(src.with_suffix('.json'))
        assert sha(src)==meta['sha256']
        with np.load(src) as o:z=pd.DataFrame(o['data'],columns=cols)
        row={k:v for k,v in meta.items() if k not in ('inheritance','shape','food','sha256','completed')}
        # Use actual inheritance rule rather than the old display alias for mutation-only runs.
        row['rule']=d['rule']
        row.update(meta['inheritance'])
        alive_a=(z.early_loss<0);alive_b=(z.late_loss<0)
        delta=alive_a.astype(float)-alive_b.astype(float)
        row.update(pre_survive=float(np.mean(z.N0>0)),early=alive_a.mean(),late=alive_b.mean(),survival_gap=delta.mean(),se=delta.sem(),both=int((alive_a&alive_b).sum()),
            ratio_shift=(z.late_ratio_late-z.early_ratio_late).mean(),trait_shift=(z.late_x_late-z.early_x_late).mean(),
            sd_switch=z.late_sd_switch.mean(),x_switch=z.late_x_switch.mean(),N_switch=z.late_N_switch.mean(),
            x_later=z.late_x_late.mean(),origin_N=z.N0.mean(),N_min=z.late_minimum.mean())
        rows.append(row)
    e=pd.DataFrame(rows)
    e.to_csv(R/'summary.csv',index=False)
    a=e[e.layer=='assortment'].pivot(index='rho',columns='convention',values='survival_gap')
    print(a.round(3).to_string())
    for layer in ('duration','ramp_bridge','ramp_edge','cycles','lookup'):
        print(layer)
        print(e[e.layer==layer].pivot(index='value',columns='rule',values='survival_gap').round(3).to_string())
if __name__=='__main__':
    if 'score' not in sys.argv:run()
    score()
