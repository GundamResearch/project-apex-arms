"""CD2. Instrumented 264-update worlds, with a matched 2x2 and CC replays."""
from founder_flow import *
import threading
import concurrent.futures as futures
import os,json
import habitat
from itertools import product
local=threading.local()
REPLAYS=['reference','H0','H','H0R0','H0R','HR0','isolation','free','constant','damped','early','dry','wet','open','wooded',
         'wide','unpredictable','no_scavenging','reverse','lean','alternative','variety','half','lottery']
RECHECK=[('no_access','whole','blocked'),('off','disabled','enabled'),('unexpressed','silent','enabled')]
def design_cd(group):
    modes={}
    n={'main':4096,'stress':512}[group]
    if group=='main':
        for q,stable in product([False,True],repeat=2):
            name=('uniform' if q else 'weighted')+('_fixed' if stable else '')
            x=dict(drift=float(q))
            if stable:x.update(extras=dict(spread=0.),mutation=0.)
            h=conditions_cc(1.5,name,223,**x)
            modes[name]=dict(p='whole',a='enabled',h=h)
    else:
        book={s['name']:(i,s) for i,s in enumerate(settings_cc('stress'))}
        for name in REPLAYS:
            j,h=book[name];modes[name]=dict(p='whole',a='enabled',h=h,cell=j)
        for name,p,a in RECHECK:modes[name]=dict(p=p,a=a,h=book['reference'][1],cell=0)
    files=['descent_panel.py','descent.py','founder_flow.py','founder_flow.h','interference.py','interference_panel.py',
          'interference.h','handling_trial.py','handling.py','motor_world.py','burden.h','arena.h','animal.h','behaviour.h','ledger.h']
    return dict(group=group,n=n,width=64,cap=64,settings=modes,labels=list(modes),regions=list(KEYS),
        summary=SIDES,by_coordinate=PER_TAG,genes=GENE_NAMES,times=AGES_CD.tolist(),seed=SEED,shadow_key=SHADOW_KEY,
        source={f:sha(ROOT/'src'/f) for f in files},inputs={f:sha(CA/f) for f in ['reference.csv.gz','arcs.csv','design.json']})
def calc_worker(h,p,a,start,n):
    if not hasattr(local,'s'):local.s=Descendants(False)
    t=perf_counter()
    b,x,m=ancestry_run(local.s,h,n,start,p,a)
    y,z=history_cd(b,m['seed'])
    if h['drift']:
        np.testing.assert_allclose(y[...,1],y[...,2],rtol=5.e-8,atol=1.e-9)
    if h['mutation']==0.:
        np.testing.assert_allclose(x['initial'],x['end'],rtol=1.e-10,atol=1.e-10)
    q=dict(summary=y,by_coordinate=z,census=b['c'].astype('u1'),terminal=x['terminal'],
           start=x['initial'],end=x['end'],receipts=x['claims'],market=x['market'])
    return q,m,perf_counter()-t
def path_cd(group,name,o):
    return CD/group/f'{name}_{o:04d}.npz'
def run_cd(group,njobs):
    folder=CD/group;folder.mkdir(exist_ok=True,parents=True);design=design_cd(group)
    f=folder/'design.json'
    if f.exists():assert get(f)==design
    else:put(f,design)
    sig=sha(f);total=design['n']*len(design['settings']);done=0
    width=design['width'];new=0;t0=perf_counter()
    batches=[]
    for start in range(0,design['n'],width):
        for name,ctl in design['settings'].items():
            path=path_cd(group,name,start)
            if path.exists() and path.with_suffix('.json').exists():
                m=get(path.with_suffix('.json'));assert m['sha']==sha(path) and m['design']==sig and m['start']==start
                done+=width;continue
            batches.append((path,start,ctl))
    if not batches:return
    calc_cd();s=Descendants(False)
    for name,ctl in design['settings'].items():
        cm.maps(ctl['h']['force'],ctl['h']['mode'],.04,1,tuple(KEYS))
    del s
    with Meter(1.) as meter,ThreadPoolExecutor(njobs) as pool:
        # Two adjacent groups in flight avoid waiting on a slow last worker.
        def submit(start,ctl):
            h,p,a=ctl['h'],ctl['p'],ctl['a']
            return [pool.submit(calc_worker,h,p,a,start+j,4) for j in range(0,width,4)]
        queue=[submit(i,c) for f,i,c in batches[:2]]
        for j,(path,start,ctl) in enumerate(batches):
            meter.active=path.stem
            t=perf_counter()
            q,m,elapsed=zip(*(f.result() for f in queue.pop(0)))
            if j+2<len(batches):queue.append(submit(*batches[j+2][1:]))
            assert all(v['seed']==m[0]['seed']+i*4 for i,v in enumerate(m))
            stats=dict(start=start,configuration=ctl,seed=m[0]['seed'],n=width,design=sig,threads=njobs,
                consumers=np.sum([v['consumers'] for v in m],axis=0).tolist(),parents=sum(v['parents'] for v in m),
                tags=sum(v['character_draws'] for v in m),worst=max(v['budget'] for v in m),
                checks={k:max(v['checks'][k] for v in m) for k in m[0]['checks']},
                ledger=np.max([v['max_err'] for v in m],0).tolist(),worker_s=sum(elapsed),engine='FP64 CPU')
            combined={k:np.concatenate([u[k] for u in q]) for k in q[0]}
            checkpointer(path,stats,combined)
            new+=width;done+=width
            if j<4 or j%4==3 or done==total:
                print(group,done,total,path.name,round(perf_counter()-t,2),round(perf_counter()-t0,2),flush=True)
            if meter.records and j%16==15:dump(folder/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
    if meter.records:dump(folder/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
    put(folder/('timing_'+meter.stamp.replace(':','-')+'.json'),dict(new=new,seconds=perf_counter()-t0,
           workers=njobs,stats=meter.stats(),phenotype='CPU host library, separate from concurrent GPU load'))
if __name__=='__main__':
    for group in sys.argv[1:] or ['main','stress']:run_cd(group,int(os.environ.get('APEX_JOBS','8')))
