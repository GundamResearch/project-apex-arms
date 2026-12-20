"""BH. Design audit prior to choosing a main resource account."""
from community import *
from itertools import product
L=BH/'stress'
SEED=710553823
PARAMS=['meal','excess','days','resource','fecund','competition','random_parent']
DESIGN=list(product([.075,.13,.20,.40],[0.,.30,1.],[2.0,4.8],[.43,.86,1.40],[.79,1.1],[0,1],[0,1]))
REP=32;CELLS=8
def world(i,j,account=0.):
    meal,excess,days,res,b,riv,neut=DESIGN[i]
    return spec(seed=SEED+j,competitor='evolving' if riv else 'absent',controls=dict(meal=meal,excess=excess,days=days,resource=res,fecund=b,neutral=neut,account=account))
def run(account=0.,L=L):
    L.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(DESIGN,columns=PARAMS).to_csv(L/'design.csv',index_label='condition')
    sim=Simulator(single=False)
    with Meter(.6) as log:
        for i in range(0,len(DESIGN),CELLS):
            f=L/f's{i:03d}.npz';m=f.with_suffix('.json')
            if m.exists() and f.exists():assert get(m)['sha']==sha(f);continue
            log.active=f.stem
            b=perf_counter()
            sim.allocate([world(k,j,account) for k in range(i,i+CELLS) for j in range(REP)])
            d=sim.run(times=[0,31,95,191,263],keep=True)
            gpu=perf_counter()-b
            log.active='aggregate'
            adult=d['snapshot'].sum(axis=2)
            q=d['qc']
            terminal=d['terminal']
            # Inspect directly the endpoint offspring, without filtering non-zero bodies by gene value.
            u=d['genes'][:,:,:sim.cap,:]
            v=np.arange(sim.cap)<terminal[:,:,0,None]
            w=np.maximum(1,v.sum((1,2)))
            near=(u[:,:,:,0]>(.75-.052))&v
            expensive=(u[:,:,:,25]>.95)&v
            moments=np.column_stack([near.sum((1,2))/w,expensive.sum((1,2))/w,(u[:,:,:,0]*v).sum((1,2))/w])
            with f.with_suffix('.tmp').open('wb') as t:np.savez_compressed(t,records=adult,terminal=terminal,bound=moments,
                occ=(q[...,:4]>0).sum(2).astype('u1'),resource=q[...,4:7].sum((0,2)))
            f.with_suffix('.tmp').replace(f)
            put(m,dict(sha=sha(f),account=account,first=i,n=sim.w,epochs=sim.steps,seconds=gpu,total_s=perf_counter()-b,
                max_err=q[...,7:12].max((0,1,2)).tolist(),breeders=q[...,:4].sum((0,1,2)).tolist()))
            print(i+CELLS,len(DESIGN),round(gpu,2),int((terminal[:,:,0].sum(1)==0).sum()),flush=True)
            if log.records:dump(L/('device_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(L/'hardware.json',dict(model=model(),stats=log.stats()))
if __name__=='__main__':run()