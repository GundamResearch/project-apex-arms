"""A paired pitch recovery search, separate from the biological comparison.
Same 21 links, no trunk hinge. Every corrective moment has an equal opposing reaction.
Additional positive internal work counts against each policy in the search.
"""
from stride import *
SEED=1613550
def decode(v):
    H=parent([626,1210,304,955][int(v[0])%4]).copy()
    H[:3]+=np.array([.036,.027,.043])*v[1:4]
    m=command(0.,0.,.85)
    # Gains in kNm at the eight joints.
    m[16:23]=np.array([140,24,12,80,60,10.,.8])*v[4:11]
    m[23:39]=np.array([120.,100.,65.,15., 18.,19.,11.,3., 24.,22.,16.,5., 4.,4.,3.,1.])*v[11:27]
    m[39:47]=np.array([35.,30.,28.,7.,40.,35.,28.,7.])*v[27:35]
    m[47]=v[35]*.25
    return H,m
def generate(n):
    v=2*qmc.Sobol(36,scramble=True,seed=SEED).random_base2(7)-1.
    v[:,0]=[0,0,0,1,0,2,0,3]*16
    v[:,1:4]=0
    v[::2,11:35]=0
    v[1::3,4:35]*=.24
    v[::5,7:10]=0
    v[:12]=0
    v[:12,4]=np.array([0,.05,.1,.17,.3,.6,1.,-.03,-.08,-.15,-.25,-.5])
    v[:12,5]=v[:12,4]*.94
    stage='torsion';d=BASE/stage;d.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(SEED+1);genomes=[];top=[];allrows=[];tic=time.perf_counter()
    for g in range(17):
        if g:
            candidates=sorted(top,key=lambda q:(-q['score'],q['n']))[:16]
            v=[]
            for j in range(24):
                a=genomes[candidates[int(16*rng.random()**1.9)]['n']].copy()
                b=genomes[candidates[rng.integers(16)]['n']]
                if rng.random()<.4:
                    u=rng.uniform(0,.55)
                    a[4:]+=(b[4:]-a[4:])*u
                s=rng.choice([.007,.015,.033,.07,.12,.23])
                f=rng.normal(size=35)*s
                f[:3]*=rng.choice([0.,.6,1.])
                if j%5==0:f[10:]=0.
                a[1:]=np.clip(a[1:]+f,-1,1)
                v.append(a)
        cases=[];start=len(genomes)
        for a in v:
            i=len(genomes);h,m=decode(a);genomes.append(a)
            cases.extend(plan(stage,i,m,h,law,target=6.)for law in ['box','disk'])
        with Meter('torsion_%02d'%g,1.)as meter,ThreadPoolExecutor(n)as pool:
            meter.stage='paired'
            for f in as_completed([pool.submit(solve,c)for c in cases]):
                allrows.append(f.result())
                if len(allrows)%64==0:
                    print('Completed',len(allrows),int(time.perf_counter()-tic),flush=True)
        for i in range(start,len(genomes)):
            rr=sorted([q for q in allrows if q['number']==i],key=lambda a:a['law'])
            a,b=rr
            s=[q['score']-.055*q['pos_J']/q['seconds']/10000. for q in rr]
            top.append(dict(n=i,gen=g,minimum=min(a['posture'],b['posture']),box=a['posture'],disk=b['posture'],
                score=min(s)+.12*sum(s),power=(a['pos_J']+b['pos_J'])/(a['seconds']+b['seconds'])))
        table(BASE/'torsion.csv',sorted(allrows,key=lambda z:z['id']))
        table(BASE/'torsion_rank.csv',top)
        np.save(BASE/'torsion_genes.npy',np.stack(genomes),allow_pickle=False)
        best=max(top,key=lambda q:q['score'])
        checkpoint('torsion_generation',gen=g,n=len(allrows),best=best['n'],duration=best['minimum'])
        print(g,len(allrows),best,max(q['minimum']for q in top),int(time.perf_counter()-tic),flush=True)
if __name__=='__main__':generate(int(sys.argv[1]))