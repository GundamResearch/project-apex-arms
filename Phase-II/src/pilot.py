from community import *
def run():
    BH.mkdir(exist_ok=True,parents=True)
    rows=[]
    sim=Simulator(single=False)
    with Meter(.25) as log:
        for v in ['historic','mixed','wooded','dry']:
            for mode in ['native','isolated','shelf']:
                w=[spec(seed=399111+jj,mode=mode,force=v,start=start,competitor=comp) for comp in ('absent','evolving') for start in ('plains','wide') for jj in range(64)]
                log.active=v+'_'+mode
                before=perf_counter();sim.allocate(w);sim.sync()
                t=perf_counter();out=sim.run()
                y=out['snapshot'][-1].sum(1)
                for k in range(4):
                    q=y[k*64:k*64+64]
                    n=q[:,0]
                    pop=out['terminal'][k*64:k*64+64].sum(1)
                    a=w[k*64]
                    m=dict(force=v,path=mode,start=a.start,comp=a.competitor,n=len(n),extinct=int((pop[:,0]==0).sum()),rival_out=int((pop[:,1]==0).sum()),
                        focal=pop[:,0].mean(),rival=pop[:,1].mean(),small=pop[:,2].mean(),large=pop[:,3].mean())
                    for g in ['kg_body','L','A','J','G','coverage','learn','retain','social','carrion','held','out','kill','estimate','fitness']:
                        m[g]=np.mean(q[n>0,FIELDS['focal.'+g]]/n[n>0]) if np.any(n>0) else np.nan
                    rows.append(m)
                dump(BH/'pilot.csv',rows)
                dump(BH/'pilot_device.csv',log.records)
                print(v,mode,round(t-before,3),round(perf_counter()-t,3),[r['extinct'] for r in rows[-4:]],round(rows[-2]['L'],3),flush=True)
if __name__=='__main__':run()