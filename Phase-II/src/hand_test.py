"""BO. Fixed-body assays of opportunity, investment, and incremental order."""
from assay import *
from regional import checkpointer
from itertools import permutations,product
OB=ECO/'hands'
SALT=80031779
PHYSFILES=('trunk','compact','limited','offset')
KEYSARM=('arm','flex','arc','grip')
TARGET=np.log([1.35,1.60,1.30,1.20])
PLAN=np.array([[float((i>>k)&1) for k in range(4)] for i in range(16)]+[[-.5]*4,[.25]*4,[.50]*4,[.75]*4])
PATH=np.array([np.cumsum([0]+[2**k for k in q]) for q in permutations(range(4))])
PANELS=1024
BATCHSIZE=8
DRAW=512
BLOCK=8
FAMILY=['near','broad']
def logscale(a,b,v):return a*(b/a)**v
def physical(family,j,v):
    # Two related designs, initialized with identical standardized coordinates.
    wide=family=='broad'
    g=G0.copy();a=H0.copy();b=H1.copy()
    g[0]=np.log(logscale(2400 if wide else 4600,12400,v[0])/an.M0)
    g[1]=np.log(logscale(.81 if wide else .925,1.13,v[1]))
    g[13]=np.log(logscale(.88 if wide else .93,1.10,v[2]))
    g[25]=g[24]=0.
    a[0]=np.log(logscale(.30 if wide else .55,2.1,v[3]))
    b[0]=np.log(logscale(2.2,7.5,v[4]))
    a[1:4]=[.10,.25,.24]+v[5:8]*[.45,.45,.53]
    b[1:4]=[.2,.15,.18]+v[8:11]*[.54,.56,.55]
    k=int(v[11]*264);z=int(v[12]*8)
    p=dict(account=1.,social=0.,scav=0.,fmr=v[13],days=1.75+2.7*v[14],meal=.09+.10*v[15],
          gap=(.72+1.68*v[16] if wide else 1.40+.9*v[16]),
          armcost=logscale(.3 if wide else .8,1.6 if wide else 1.25,v[17]),
          armrisk=logscale(.12 if wide else .65,2. if wide else 1.5,v[18]),
          pressure=logscale(.17 if wide else .72,1.25,v[19]),
          oppose=logscale(.55 if wide else .68,2.2 if wide else 1.4,v[20]),
          contact=logscale(.65 if wide else .8,3.2 if wide else 1.25,v[21]),
          predictable=v[22],contrast=.65+1.5*v[23])
    return dict(id=j,family=family,step=k,region=z,epoch=66.-(k+.5)/4,
        **{n:float(g[AG.index(n)]) for n in ('mass','head','neck')},**p,
        **{'s_'+n:float(a[i]) for i,n in enumerate(HG)},**{'b_'+n:float(b[i]) for i,n in enumerate(HG)})
def environments(seed=SALT):
    rows=[]
    g=G0.copy();a=H0.copy();b=H1.copy()
    param=dict(account=1.,social=0.,scav=0.)
    cols=physical('near',0,np.zeros(24))
    r=dict(id=0,family='reference',step=0,region=0,epoch=65.875,mass=0.,head=0.,neck=0.)
    for n in cols:
        if n in r:continue
        if n.startswith('s_'):r[n]=a[HG.index(n[2:])]
        elif n.startswith('b_'):r[n]=b[HG.index(n[2:])]
        else:r[n]=param.get(n,DEFAULT[n])
    rows.append(r)
    assert len(r)==len(cols)
    data=qmc.Sobol(24,scramble=True,seed=seed).random_base2(10)
    for family in FAMILY:
        for v in data:rows.append(physical(family,len(rows),v))
    return rows
@lru_cache(maxsize=1)
def forcing():return scene()
def make(conf):
    g=G0.copy()
    g[25]=g[24]=0.
    for n in ['mass','head','neck']:g[AG.index(n)]=conf[n]
    a,b=[np.array([conf[m+'_'+n] for n in HG]) for m in ('s','b')]
    p=pars(**{k:v for k,v in conf.items() if k in PARAM})
    return g,a,b,forcing()[int(conf['step']),int(conf['region'])],p
def trial_rows(cons,batches,start,count,plan=PLAN):
    # Keep streams aligned across objects and experimental contrasts. Distinct across environments and repeated batches.
    rows=[]
    for h in cons:
        g,a,b,e,p=make(h)
        for j in range(start,start+batches):
            seed=7734107*100000000+int(h['id'])*10000+j
            for status in (0,1):
                pq=p.copy()
                pq[PARAM.index('contact')]*=status
                for vertex in plan:
                    f=g.copy();f[3:7]=TARGET*vertex
                    rows.append(scenario(f,a,b,e,pq,seed))
    return rows
def trial(u,table,batches=BATCHSIZE,samples=DRAW,start=0,plan=PLAN):
    seq=trial_rows(table,batches,start,samples,plan)
    data=[]
    for i in range(0,len(seq),min(4096,1048576//samples)):
        part=seq[i:i+min(4096,1048576//samples)]
        y,_=u.trial(part,samples,aggregate=True)
        data.append(y)
    values=np.concatenate(data).reshape(len(table),batches,2,len(plan),len(STATS))
    assert np.isfinite(values).all()
    assert np.max(abs(values[:,:,0,:,STATS.index('held')]))==0.
    for key in ['daily','area','hot','cold','risk']:
        np.testing.assert_array_equal(values[:,:,0,:,STATS.index(key)],values[:,:,1,:,STATS.index(key)])
    return values,len(seq)*samples
def evaluate(u,part,d,log,block,settings):
    f=d/f'{u.case}_{block:04d}.npz'
    if f.is_file() and f.with_suffix('.json').exists():
        r=get(f.with_suffix('.json'))
        assert sha(f)==r['sha'] and r['design']==settings and r['cells']==[i['id'] for i in part]
        return
    log.active=f.stem;t=perf_counter()
    y,n=trial(u,part)
    rec=dict(cells=[h['id'] for h in part],case=u.case,draw=DRAW,batches=BATCHSIZE,turns=u.turns,design=settings,
         n=n,decisions=n*u.turns,elapsed=perf_counter()-t)
    checkpointer(f,rec,dict(values=y))
def save_plan(rows):
    d=OB/'grid';d.mkdir(exist_ok=True,parents=True)
    plan=dict(configurations=rows,anatomy=PHYSFILES,columns=STATS,states=PLAN.tolist(),target=TARGET.tolist(),batches=BATCHSIZE,draw=DRAW,
           turns=24,block=BLOCK,seed=SALT,paths=PATH.tolist())
    f=d/'design.json'
    if f.exists():assert get(f)==json.loads(json.dumps(plan))
    else:put(f,plan)
    pd.DataFrame(rows).to_csv(OB/'assay.csv',index=False)
    return d,sha(f)
def run():
    rows=environments()
    d,sig=save_plan(rows);ts=perf_counter()
    with Meter(.7) as m:
        for case in PHYSFILES:
            u=Assay(case,single=False)
            for i in range(0,len(rows),BLOCK):
                evaluate(u,rows[i:i+BLOCK],d,m,i//BLOCK,sig)
                if i%(BLOCK*16)==0 or i+BLOCK>=len(rows):
                    print(case,i,len(rows),round(perf_counter()-ts,2),flush=True)
                    if m.records:dump(OB/('hardware_'+m.stamp.replace(':','-')+'.csv'),m.records)
            del u
    put(OB/('device_'+m.stamp.replace(':','-')+'.json'),dict(model=model(),stats=m.stats()))
if __name__=='__main__':run()
