"""BG1. Policy assay conditional on repeated opportunities. No resource feedback."""
from assay import *
from itertools import product
BRANCHES=[('no_route',0.,0.,0.),('unpredictable',0.,0.,1.),('patchy',.60,0.,1.),
          ('stable',1.,0.,1.),('reversal',1.,1.,1.),('strong',1.,0.,2.),('strong_reversal',1.,1.,2.)]
CAND=[(.24,.50)]+list(product([.08,.30,.60,.92],[.15,.60,.95]))
RULES=['active','off','random_cell','free']
SETTINGS=[(-1,0.,0.,'innate')]+[(j,a,b,k) for j,(a,b) in enumerate(CAND) for k in RULES]
SEED=3991227
BATCH=8;PER=4096
ASSETS=BG/'screens'
D=64
def settings():
    rows=[]
    for i,v in enumerate(qmc.Sobol(14,seed=SEED).random_base2(6)):
        a=H0.copy();c=H1.copy()
        a[0]=np.log(.45+1.25*v[0]);c[0]=np.log(2.+5.2*v[1])
        a[1:4]=[.10,.25,.24]+v[2:5]*[.45,.45,.53];c[1:4]=[.2,.15,.18]+v[5:8]*[.54,.56,.55]
        age=int(v[8]*264);k=int(v[9]*8);e=scene()[age,k]
        p=pars(gap=1.4+.85*v[10],fmr=v[11],days=1.8+1.4*v[12],oppose=.68+.7*v[13])
        rows.append((a,c,e,p,age,k))
    return rows
def schedule(b,idx,env):
    rows=[]
    _,stable,flip,contrast=BRANCHES[b]
    for i in idx:
        a,c,e,p0,_,_=env[i]
        for rep in range(BATCH):
            seed=SEED*1000000+i*100+rep
            for j,l,r,tag in SETTINGS:
                g=G0.copy();g[19:21]=[l,r]
                p=p0.copy()
                for name,u in dict(predictable=stable,flip=flip,contrast=contrast,social=0.,learning=float(tag!='off'),fake=float(tag=='random_cell'),mindcost=float(tag!='free')).items():
                    p[PARAM.index(name)]=u
                rows.append(scenario(g,a,c,e,p,seed))
    return rows
def part(assay,env,k,start,log):
    f=ASSETS/f'q{assay.turns:02d}_{k}_{start:02d}.npz';jj=f.with_suffix('.json')
    if f.exists() and jj.exists():assert sha(f)==get(jj)['sha'];return
    log.active='prepare'
    rows=schedule(k,range(start,start+8),env)
    out=[]
    log.active=f.stem
    sync();t=perf_counter()
    for i in range(0,len(rows),256):
        a,_=assay.trial(rows[i:i+256],PER,aggregate=True)
        out.append(a)
    sync();sec=perf_counter()-t
    y=np.concatenate(out).reshape(8,BATCH,len(SETTINGS),len(STATS))
    assert np.isfinite(y).all()
    # The off switch must preserve zero memories. The small skull allocation
    # difference between innate and off is physical and is not rounded away.
    assert np.all(y[:,:,2::4,16]==0.) and np.all(y[:,:,0,16]==0.)
    # Changing only direct neural expenditure can also alter the reward scaling.
    log.active='save'
    with f.with_suffix('.tmp').open('wb') as a:np.savez_compressed(a,mean=y)
    f.with_suffix('.tmp').replace(f)
    put(jj,dict(sha=sha(f),turns=assay.turns,scenario=k,first=start,replicates=len(rows)*PER,decisions=len(rows)*PER*assay.turns,
         runtime=sec,block=BATCH,per=PER,precision=64,registers=assay.k.num_regs))
    print(f.stem,round(sec,2),len(rows)*PER,flush=True)
def run():
    save();ASSETS.mkdir(exist_ok=True,parents=True)
    env=settings()
    dump(BG/'regimes.csv',[dict(id=i,name=s,stability=b,flip=c,contrast=d) for i,(s,b,c,d) in enumerate(BRANCHES)])
    dump(BG/'policies.csv',[dict(i=i,combo=j,learn=l,retain=r,mode=k) for i,(j,l,r,k) in enumerate(SETTINGS)])
    dump(BG/'settings.csv',[dict(s=i,step=t,region=KEYS[r],**dict(zip(COLUMNS,e)),**dict(zip(PARAM,p)),
        **{'small_'+k:x for k,x in zip(HG,a)},**{'large_'+k:x for k,x in zip(HG,c)}) for i,(a,c,e,p,t,r) in enumerate(env)])
    with Meter(.50) as log:
        for n in [24,8,64]:
            trial=Assay(turns=n,single=False)
            for k,start in product(range(len(BRANCHES)),range(0,D,8)):
                part(trial,env,k,start,log)
                if log.records:dump(BG/('device_'+log.stamp.replace(':','-')+'.csv'),log.records)
            del trial
    put(BG/'device.json',dict(model=model(),stats=log.stats()))
if __name__=='__main__':run()