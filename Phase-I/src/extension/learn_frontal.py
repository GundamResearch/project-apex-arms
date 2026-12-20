"""Local exploratory tuning of a compliant off-axis hip around four archived starts."""
from frontal import *
PARENTS=(626,1210,304,955)
SEED=1612055
def build(x):
    i=round(float(x[0]))%4;v=parent(PARENTS[i]).copy();v[:3]+=x[1:4]*np.array([.05,.06,.09])
    v[3:]*=1.0 if x[4]>.15 else max(0.,.5+.5*x[4])
    stiffness=11000.*np.exp(.84*x[5])
    damping=180.*np.exp(.65*x[6])
    peak=115.+42.*x[7]
    rad=.0034*11000/stiffness
    k=rad*np.array([30.,4.,12.,6.,2.,1.6])
    c=params(stiffness,damping,peak,x[8]*.35,x[9]*rad,x[10]*rad,x[11]*rad,x[12:18]*k,x[18:24]*k)
    return v,c
def main(n):
    v=2*qmc.Sobol(24,scramble=True,seed=SEED).random_base2(7)-1
    v[:,0]=np.arange(128)%4
    v[::4,12:]*=.15;v[1::4,9:]*=.5
    v[:4,1:]=0;v[:4,4]=1
    rng=np.random.default_rng(SEED+1);tic=time.perf_counter()
    records=[];genomes=[];trial=[];stage='tuning';d=BASE/stage
    d.mkdir(exist_ok=True,parents=True)
    for step in range(7):
        if step:
            sel=sorted(records,key=lambda z:(-z['score'],z['index']))[:14]
            v=[]
            for ix in range(24):
                q=sel[rng.integers(len(sel))]
                z=genomes[q['index']].copy()
                scale=rng.choice([.015,.04,.11,.19,.27])
                z[1:]=np.clip(z[1:]+scale*rng.standard_normal(23),-1,1)
                v.append(z)
        plan=[];start=len(genomes)
        for z in v:
            h,c=build(z);i=len(genomes);genomes.append(z)
            for law in ('box','disk'):
                plan.append(item(stage,i,c,H=h,target=5.5,law=law))
        with Meter('frontal_tune_%02d'%step,1.)as meter,ThreadPoolExecutor(n)as pool:
            meter.stage='paired'
            for task in as_completed([pool.submit(solve,o)for o in plan]):
                trial.append(task.result())
                if len(trial)%64==0:print('solved',len(trial),'calls in',time.perf_counter()-tic,flush=True)
        for i in range(start,len(genomes)):
            cells=sorted([r for r in trial if r['number']==i],key=lambda q:q['law'])
            vals=[q['score']-.1*q['pos_J']/10000./q['seconds'] for q in cells]
            assert len(cells)==2
            records.append(dict(index=i,round=step,box=cells[0]['posture'],disk=cells[1]['posture'],score=min(vals)+.15*np.mean(vals),minimum=min(r['posture']for r in cells)))
        table(BASE/'tuning.csv',sorted(trial,key=lambda z:z['id']))
        table(BASE/'search.csv',records)
        np.save(BASE/'genomes.npy',np.asarray(genomes),allow_pickle=False)
        best=max(records,key=lambda z:z['score'])
        checkpoint('frontal_tune',step=step,integrations=len(trial),best=best['index'],duration=best['minimum'])
        print(step,len(genomes),best,max(q['minimum']for q in records),round(time.perf_counter()-tic),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
