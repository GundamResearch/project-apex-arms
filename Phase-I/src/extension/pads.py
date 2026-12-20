"""A fixed-budget test of how the assumed plantar contact map affects unassisted motion."""
from frontal import *
PARENTS=[626,1210,304,955]
SEED=1613008
WIDTH=np.array([.090,.186,.046,.062,.086,.075])
def decode(v):
    k=int(v[0])%4
    h=parent(PARENTS[k]).copy()
    h[:3]+=np.array([.075,.075,.095])*v[7:10]
    h[3:]=np.clip(h[3:]+np.array([.15]*12)*v[10:],-1.,1.)
    z=WIDTH*v[1:7]
    return h,z
def plan(i,v):
    h,z=decode(v)
    return [dict(item('pads',i,H=h,law=g,target=6.),pad=z)for g in ['box','disk']]
def tune(n):
    v=2*qmc.Sobol(22,scramble=True,seed=SEED).random_base2(7)-1
    v[:,0]=np.arange(128)%4
    v[:,10:]=0
    v[::3,1:7]*=.24;v[::2,7:10]*=.24
    v[:4,1:]=0
    rng=np.random.default_rng(SEED+1)
    allsets=[];rows=[];top=[];tic=time.perf_counter()
    d=BASE/'pads';d.mkdir(exist_ok=True,parents=True)
    for step in range(11):
        if step:
            elite=sorted(top,key=lambda z:(-z['score'],z['n']))[:16]
            v=[]
            for i in range(24):
                e=elite[min(15,int(16*rng.random()**1.75))]
                u=allsets[e['n']].copy()
                sigma=rng.choice([.008,.035,.07,.15,.35])
                if rng.random()<.36:u[1:]=.75*u[1:]+.25*allsets[rng.choice([q['n']for q in elite])][1:]
                u[1:]=np.clip(u[1:]+sigma*rng.normal(size=21),-1,1)
                v.append(u)
        start=len(allsets);cases=[]
        for p in v:
            i=len(allsets);allsets.append(p);cases+=plan(i,p)
        with Meter('pads%02d'%step,1.)as meter,ThreadPoolExecutor(n)as pool:
            meter.stage='paired'
            for f in as_completed([pool.submit(solve,c)for c in cases]):
                r=f.result();rows.append(r)
                if len(rows)%64==0:print('Completed',len(rows),int(time.perf_counter()-tic),flush=True)
        for i in range(start,len(allsets)):
            a,b=sorted([q for q in rows if q['number']==i],key=lambda q:q['law'])
            value=min(a['score'],b['score'])+.1*(a['score']+b['score'])
            top.append(dict(n=i,gen=step,minimum=min(a['posture'],b['posture']),box=a['posture'],disk=b['posture'],score=value))
        table(BASE/'pads.csv',sorted(rows,key=lambda z:z['id']))
        table(BASE/'pads_rank.csv',top)
        np.save(BASE/'pads_genes.npy',np.stack(allsets),allow_pickle=False)
        best=max(top,key=lambda q:q['score'])
        checkpoint('pads_generation',gen=step,n=len(rows),best=best['n'],duration=best['minimum'])
        print(step,len(rows),best,max(q['minimum']for q in top),int(time.perf_counter()-tic),flush=True)
if __name__=='__main__':tune(int(sys.argv[1]))