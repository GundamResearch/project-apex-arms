"""CC2. Six matched policies, real transfers and preserved counterfactuals."""
from interference import *
import sys,json
ACCESS=['blocked','enabled']
ADAPT={
    'reference':{},'half':dict(dividend=.5),'residue':dict(dividend=0.),'lottery':dict(lottery=True),
    'H0':dict(guild='H0'),'H':dict(guild='H'),'H0R0':dict(guild='H0R0'),'HR0':dict(guild='HR0'),'H0R':dict(guild='H0R'),
    'smooth':dict(account=2.),'legacy':dict(account=0.),'no_scavenging':dict(extras=dict(scav=0.)),
    'lean':dict(rich=.82),'abundant':dict(food='usual'),'growing':dict(food='delayed'),
    'unpredictable':dict(regime='wind'),'alternating':dict(regime='flip'),'normal':dict(regime='ordinary'),
    'delay_half':dict(delay=.5),'no_delay':dict(delay=0.),'delay_twice':dict(delay=2.),
    'no_peer_update':dict(social=0.),'no_arm_opportunity':dict(threat=0.),'no_rival_use':dict(other=0.),
    'no_axis':dict(sd_axis=0.,rival_axis=0.),'shoulder_full':dict(norm=1.),'friction':dict(mu=.65),
    'alternative':dict(alternative=.65),'broader':dict(shape=0),'taller':dict(shape=2),'variety':dict(load_code=-3,shape=-1),
    'fixed_length':dict(rigid=True),'allocation_only':dict(envelope='allocation'),'no_drift_bias':dict(early=2.),
    'neutral':dict(drift=1.),'cost_low':dict(work=.5,risk=.5),'cost_high':dict(work=3.,risk=3.),
    'open':dict(force='open'),'wooded':dict(force='wooded'),'constant':dict(force='constant'),
    'damped':dict(force='damped'),'dry':dict(force='dry'),'wet':dict(force='wet'),'early':dict(force='early'),
    'omit':dict(force='omit'),'analogue':dict(force='analogue'),'reverse':dict(force='reverse'),
    'isolation':dict(mode='isolated'),'free':dict(mode='free'),'wide':dict(start='wide'),
    'same_claim':dict(threat=.6,dividend=0.,sd_axis=0.,rival_axis=0.),
    'variable_access':dict(load_code=-2,shape=-1,meat_share=.18)}
def settings_cc(group):
    if group=='main':
        for j,(rom,k) in enumerate(product([1.,1.5,1.75],[4,-1])):
            yield conditions_cc(rom,'fixed60' if k==4 else 'mixed',211+j,load_code=k)
    elif group=='stress':
        for label,d in ADAPT.items():yield conditions_cc(1.5,label,219,**d)
    else:raise KeyError(group)
def design_cc(group):
    return dict(group=group,n=4096 if group=='main' else 512,width=512,access=ACCESS,policies=POL,cells=list(settings_cc(group)),
        regions=list(KEYS),history=HISTORY,columns=ALL,genes=GENE_NAMES,seed=SEED,transfer=MARKET,fields=LOG_FIELDS,channels=TXNAMES,
        sample=TAKE,derived=Endpoints.names,cuts=CUTS.tolist(),steps=264,turns=24,inputs={k:sha(CA/k) for k in ['arcs.csv','reference.csv.gz','design.json']},
        source={k:sha(ROOT/'src'/k) for k in ['interference_panel.py','interference.py','interference.h','handling.py',
              'motor_world.py','handling_trial.py','burden.h','animal.h','behaviour.h','arena.h','ledger.h']})
def file_cc(group,j,a,p,off):
    return CC/group/f'r{j:02d}_{a}_{p}_{off:04d}.npz'
def validate_cc(h,z,m,off,n):
    assert m['seed']==SEED+100000*h['block']+off and m['n']==n and m['steps']==264
    if h['rival']=='absent' or h['threat']==0.:
        assert not z['claims'][:,:,1:14].any()
        assert not z['market'][:,:,:6].any()
    if m['policy']=='blocked':assert not z['market'][:,0,2].any()
    if h['dividend']==0.:assert not z['market'][:,:,3:6].any()
    if h['sd_axis']==0.:assert not z['end'][:,27].any()
    if h['scope']=='allocation':assert abs(z['end'][:,:26]-z['start'][:,:26]).max()<1.e-10
def run(group):
    plan=design_cc(group)
    out=CC/group;out.mkdir(exist_ok=True,parents=True);f=out/'design.json'
    if f.exists():assert get(f)==json.loads(json.dumps(plan))
    else:put(f,plan)
    sig=sha(f);n=plan['n'];size=plan['width']
    total=6*n*len(plan['cells']);done=0;s=None;task=None;fresh=0;t0=perf_counter()
    with Meter(.75) as meter,ThreadPoolExecutor(1) as service:
        for off in range(0,n,size):
            for j,h in enumerate(plan['cells']):
                for p,a in product(POL,ACCESS):
                    target=file_cc(group,j,a,p,off);side=target.with_suffix('.json')
                    done+=size
                    if target.exists() and side.exists():
                        m=get(side);assert m['sha']==sha(target) and m['design']==sig and m['cell']==j
                        continue
                    if s is None:s=Interference()
                    meter.active=target.stem
                    z,m=one_job(s,h,size,off,p,a)
                    validate_cc(h,z,m,off,size)
                    if task:task.result()
                    task=service.submit(checkpointer,target,m|dict(design=sig,cell=j),z)
                    fresh+=1
                    if fresh==1 or done%(size*3)==0 or done==total:
                        print(group,done,total,j,a,p,round(m['seconds'],2),round(perf_counter()-t0,2),flush=True)
                        if meter.records:dump(out/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
        if task:task.result()
        if meter.records:dump(out/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
    if fresh:put(out/('timing_'+meter.stamp.replace(':','-')+'.json'),dict(model=model(),fresh=fresh,seconds=perf_counter()-t0,stats=meter.stats()))
if __name__=='__main__':
    for group in sys.argv[1:] or ('main','stress'):run(group)
