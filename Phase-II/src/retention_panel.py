"""CE2. 3 guild switches, 2 timing cutoffs and matched stresses."""
from retention import *
from collections import OrderedDict
from itertools import product
import json
STRESS={k:(ADAPT[k],'whole','enabled') for k in ['H0','H','H0R0','H0R','HR0','abundant','growing','lean',
            'unpredictable','alternating','normal','open','wooded','dry','early','constant','isolation','free','wide',
            'no_scavenging','no_peer_update','no_delay','delay_twice','lottery','alternative','cost_high','friction']}
STRESS.update(unexpressed=({},'silent','enabled'),off=({},'disabled','enabled'),no_access=({},'whole','blocked'),
            no_mutation=({'mutation':0.},'whole','enabled'),no_spread=({'extras':dict(spread=0.)},'whole','enabled'))
def design_ce(group):
    settings={}
    if group=='main':
        n=4096
        h=conditions_cc(1.5,'reference',225)
        for name in AWAKE:
            settings[name]=dict(treatment='reference',switch=name,policy='whole',access='enabled',h=h)
    elif group=='stress':
        n=1024
        for k,(change,p,a) in STRESS.items():
            h=conditions_cc(1.5,k,226,**change)
            for j in ['7','6']:settings[k+'_'+j]=dict(treatment=k,switch=j,policy=p,access=a,h=h)
    else:raise KeyError(group)
    files=['retention_panel.py','retention.py','descent.py','founder_flow.py','founder_flow.h',
          'interference.py','interference_panel.py','interference.h','handling_trial.py','handling.py',
          'motor_world.py','burden.h','arena.h','animal.h','behaviour.h','ledger.h']
    return dict(group=group,n=n,width=256,cap=64,settings=settings,labels=list(settings),regions=list(KEYS),
        summary=SIDES,by_coordinate=PER_TAG,genes=GENE_NAMES,times=AGES_CD.tolist(),seed=SEED,shadow_key=SHADOW_KEY,
        switches={k:[list(pair) for pair in v] for k,v in AWAKE.items()},
        source={f:sha(ROOT/'src'/f) for f in files},inputs={f:sha(CA/f) for f in ['reference.csv.gz','arcs.csv','design.json']})
def path_ce(group,label,start):
    return CE/group/f'{label}_{start:04d}.npz'
def finish_ce(path,b,x,m,njobs):
    t=perf_counter()
    y,z=history_cd(b,m['seed'],threads=njobs)
    v=dict(summary=y,by_coordinate=z,census=b['c'].astype('u1'),terminal=x['terminal'],
           start=x['initial'],end=x['end'],receipts=x['claims'],market=x['market'])
    if m['switch'] in ('0','2','4','6'):np.testing.assert_allclose(y[...,1],y[...,2],rtol=5.e-8,atol=1.e-9)
    m.update(ancestry_s=perf_counter()-t)
    return checkpointer(path,m,v)
def run_ce(group,jobs=5):
    settings=design_ce(group);folder=CE/group;folder.mkdir(exist_ok=True,parents=True)
    f=folder/'design.json'
    if f.exists():assert get(f)==settings
    else:put(f,settings)
    sig=sha(f);width=settings['width'];N=settings['n'];total=N*len(settings['labels'])
    t0=perf_counter();live=0;done=0;record=None;s=None
    with Meter(1.) as meter,ThreadPoolExecutor(1) as queue:
        for start in range(0,N,width):
            for label,d in settings['settings'].items():
                path=path_ce(group,label,start)
                done+=width
                if path.exists() and path.with_suffix('.json').exists():
                    m=get(path.with_suffix('.json'));assert m['sha']==sha(path) and m['design']==sig and m['label']==label
                    continue
                if s is None:s=Switch()
                meter.active=path.stem
                t=perf_counter()
                b,x,m=s.process(d['h'],width,start,d['switch'],d['policy'],d['access'])
                s.sync();elapsed=perf_counter()-t
                m.update(design=sig,label=label,switch=d['switch'],start=start,engine='CUDA FP64',seconds=elapsed)
                if record:record.result()
                record=queue.submit(finish_ce,path,b,x,m,jobs);live+=width
                del b,x
                if live==width or done%(width*4)==0 or done==total:
                    print(group,done,total,label,round(elapsed,2),round(perf_counter()-t0,2),flush=True)
                    if meter.records:dump(folder/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
        if record:record.result()
    if meter.records:dump(folder/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
    if live:put(folder/('timing_'+meter.stamp.replace(':','-')+'.json'),dict(model=model(),count=live,seconds=perf_counter()-t0,stats=meter.stats()))
if __name__=='__main__':
    for group in sys.argv[1:] or ['main','stress']:run_ce(group,int(os.environ.get('APEX_JOBS','5')))
