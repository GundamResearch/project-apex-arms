"""BP7c. Compare full trajectories on every certified null path, without trajectory dumping."""
from sweep_panel import *
import assay
VERIFY=BP7/'null_worlds'
class ExactAudit:
    def __init__(self,n,xp):
        self.xp=xp
        self.n=n
        self.status=xp.zeros((265,9),dtype='u1')
    def check(self,s,arrays):
        xp=self.xp
        for j,k in enumerate(arrays):
            if k is None:continue
            x=getattr(s,k)
            y=x.shape[0]//2
            self.status[s.index,j]=xp.any(x[y:]!=x[:y])
    def __call__(self,s):
        self.check(s,['pop','pool','fert','weight','bill','report','forage','arrived','hits'])
    def end(self,s):
        self.check(s,['pop','pool',None,None,None,None,None,'arrived'])
        return s.host(self.status)
def evaluate(sim,h,cell,ghost,ref,idx):
    t=perf_counter();n=len(idx)
    seed=get(MAIN/f'p{cell:04d}.json')['start']
    initialize(sim,h,n*2)
    ks=np.stack([assay.keys(seed+int(i)) for i in idx])
    sim.seeds=sim.xp.asarray(np.vstack([ks,ks]))
    sim.params[3*n:,PARAM.index('contact')]=0.
    sim.params[3*n:,PARAM.index('early')]=0.
    sim.start();sim.store_events(0,1)
    watch=ExactAudit(n,sim.xp)
    y=sim.run(TICKS_BK,keep=True,visit=watch)
    err=watch.end(sim)
    if err.any():raise ArithmeticError((cell,np.argwhere(err).tolist()[:8]))
    np.testing.assert_array_equal(y['qc'][:,:n],y['qc'][:,n:])
    np.testing.assert_array_equal(y['snapshot'][:,:n],y['snapshot'][:,n:])
    assert sim.host(sim.total[...,5]).sum()==0
    effort=trim(sim,y,[FIELDS[k] for k in TRAJECTORY],())
    for j in (cell,ghost,ref):
        f=MAIN/f'p{j:04d}.npz'
        assert sha(f)==get(f.with_suffix('.json'))['sha']
        with np.load(f) as x:
            for k,a in effort.items():np.testing.assert_array_equal(a[:n],x[k][idx])
    return dict(cell=cell,ghost=ghost,condition=h['test'],object=h['case'],id=h['id'],rule=h['arm'],observed=n,
       updates=264*n,disagreements=int(err.sum()),compared_genetic_values=int(265*n*sim.d*6*sim.cap*NG2),
       proposals=int(sim.host(sim.total[...,:6]).sum()),queries=int(np.array(sim.runtime)[:,0].sum()),
       replay_decisions=int(y['qc'][...,:2].sum()*24),elapsed=perf_counter()-t)
def run():
    book=get(MAIN/'plan.json')
    assert book==json.loads(json.dumps(plan(False)))
    VERIFY.mkdir(exist_ok=True,parents=True)
    rows=[];trace=[]
    t=perf_counter();sim=None
    with Meter(.65) as log:
        for _,a in sorted(enumerate(book['cells']),key=lambda k:k[1]['label']['case']):
            h=a['label']
            if h['arm'] not in ('medium','liberal'):continue
            i=a['cell'];ghost=i+2;dis=i-3-int(h['arm']=='liberal')
            assert book['cells'][ghost]['label']['filter']==h['filter']+3
            assert book['cells'][dis]['label']['arm']=='off'
            with np.load(MAIN/f'p{ghost:04d}.npz') as w:
                idx=np.flatnonzero(w['first'][:,0]<0)
                assert np.array_equal(w['certified'][:,:,0].sum(1)==0,w['first'][:,0]<0)
            if len(idx)==0:continue
            if sim is None or sim.case!=h['case']:sim=Replay(h['case'],warp=1)
            for start in range(0,len(idx),256):
                pick=idx[start:start+256]
                f=VERIFY/f'b{i:04d}_{start:03d}.json'
                if f.exists():
                    item=get(f);assert item['source']==sha(MAIN/'plan.json') and item['keys']==pick.tolist()
                else:
                    log.active=f.stem
                    item=evaluate(sim,h,i,ghost,dis,pick)
                    item.update(source=sha(MAIN/'plan.json'),keys=pick.tolist())
                    put(f,item)
                rows.append({k:v for k,v in item.items() if k not in ('source','keys')})
                print(i,h['case'],h['id'],start,len(idx),round(item['elapsed'],2),round(perf_counter()-t,1),flush=True)
                trace.extend([dict(cell=i,key=int(v)) for v in pick])
        if log.records:dump(VERIFY/('device_'+log.stamp.replace(':','-')+'.csv'),log.records)
    df=pd.DataFrame(rows)
    df.to_csv(VERIFY/'checks.csv',index=False);dump(VERIFY/'seeds.csv',trace)
    totals={k:int(df[k].sum()) for k in ['observed','updates','disagreements','compared_genetic_values','proposals','queries','replay_decisions']}
    assert totals['observed']==pd.read_csv(MAIN/'implication.csv').no_grip.sum()
    print(totals,flush=True)
    put(VERIFY/'totals.json',totals|dict(duration=float(df.elapsed.sum()),device=log.stats()))
if __name__=='__main__':run()
