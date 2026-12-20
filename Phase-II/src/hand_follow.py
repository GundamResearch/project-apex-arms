"""BO2. Follow on unused tapes and transfer to other arm and contact geometries."""
from hand_score import *
CASES=PHYSFILES+('broad','hook')
BLOCKS=32
EXT=2048
SHIFT=1557
def rerun():
    table=pd.read_csv(OB/'follow.csv')
    d=OB/'retake'
    d.mkdir(parents=True,exist_ok=True)
    h=get(OB/'grid'/'design.json')
    q=[h['configurations'][i] for i in table.id]
    assert all(r['id']==i for r,i in zip(q,table.id))
    plan=h|dict(configurations=q,anatomy=CASES,batches=BLOCKS,draw=EXT,shift=SHIFT,block=1,
                selected=sha(OB/'follow.csv'),screen=sha(OB/'grid'/'design.json'))
    fn=d/'design.json'
    if fn.exists():assert get(fn)==json.loads(json.dumps(plan))
    else:put(fn,plan)
    design=sha(fn);t0=perf_counter()
    with Meter(.60) as log:
        for name in CASES:
            u=Assay(name,single=False)
            for j,conf in enumerate(q):
                f=d/f'{u.case}_{j:04d}.npz';b=f.with_suffix('.json')
                if f.exists() and b.exists():
                    hdr=get(b)
                    assert sha(f)==hdr['sha'] and hdr['design']==design and hdr['cells']==[conf['id']]
                    continue
                t=perf_counter()
                log.active=f.stem
                v,n=trial(u,[conf],batches=BLOCKS,samples=EXT,start=SHIFT)
                rec=dict(cells=[conf['id']],case=u.case,draw=EXT,batches=BLOCKS,turns=u.turns,design=design,
                   n=n,decisions=n*u.turns,elapsed=perf_counter()-t)
                checkpointer(f,rec,dict(values=v))
                if j%8==0 or j+1==len(q):
                    print(name,j,len(q),round(rec['elapsed'],2),round(perf_counter()-t0,2),flush=True)
                    if log.records:dump(d/('hardware_'+log.stamp.replace(':','-')+'.csv'),log.records)
            del u
    put(d/('device_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
def report2():
    table=pd.read_csv(OB/'follow.csv')
    info,values,metrics=read_collection(OB/'retake')
    cells=pd.DataFrame(info['configurations']).merge(table[['id','chosen']],on='id',validate='one_to_one')
    np.testing.assert_array_equal(cells.id,table.id)
    results=[];ntests=5*len(cells)*len(CASES)
    for name,j in values.items():
        z=record(j,cells,table.order.to_numpy(),ntests)
        z['case']=name;results.append(z)
    y=pd.concat(results,ignore_index=True)
    y.to_csv(OB/'retake.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    put(OB/'retake'/'size.json',metrics|dict(tests=ntests))
    print(metrics,ntests)
    print(y.groupby(['case','family']).agg(n=('id','size'),gain=('net_low',lambda q:(q>0).sum()),loss=('net_high',lambda q:(q<0).sum()),largest=('net','max'),best_low=('net_low','max'),stepwise=('all_steps','sum')).round(5).to_string())
if __name__=='__main__':rerun();report2()
