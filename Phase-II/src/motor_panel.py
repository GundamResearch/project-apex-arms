"""CA4. Signed rotation × reallocation × handling access with whole-history pairing."""
from motor_world import *
from scipy.stats import t
import json,sys
MODES=['neither','shaft','turn','both']
POLICIES=['blocked','enabled']
STRESS=dict(ordinary={},norm={'norm':1.},lim8={'width_axis':8.},free={'axis_cost':0.},price={'axis_cost':.03},
    slow={'sd_axis':.5},fast={'sd_axis':2.},rival={'rival_axis':1.},rare={'threat':.2},threat={'threat':1.},
    adaptive={'threat':-1.},lean={'rich':.82},smooth={'account':2.},round={'shape':2},broad={'shape':0},
    mix={'load_code':-1,'shape':-1},fixed_arc={'hold_rom':True},neutral={'drift':1.},no_threat={'threat':0.},
    jaws={'alternative':1.},protect={'alternative':.5},zero={'axis_cost':0.,'development':0.},
    abundant={'food':'usual'},variable={'regime':'wind'},no_rival={'rival':'absent'},
    static={'rival':'fixed','herb':False},weak={'strength':.75},friction={'mu':.55})
def conditions(group):
    if group=='main':
        for j,(rom,scope,load) in enumerate(product([1.,1.5,1.75],['allocation','full'],[4,-1])):
            yield setting0(rom,scope,'fixed60' if load==4 else 'mix40_90',151+j,load_code=load)
    elif group=='stress':
        for name,c in STRESS.items():yield setting0(1.5,'full',name,166,**c)
    else:raise KeyError(group)
def cell(h,mode):
    r=h.copy()
    if mode in ['neither','turn']:r['sd']=0.
    if mode in ['neither','shaft']:r['sd_axis']=0.
    return r
def design(group):
    return dict(group=group,n=2048 if group=='main' else 384,width=512 if group=='main' else 384,
        heads=list(conditions(group)),modes=MODES,policies=POLICIES,regions=list(KEYS),columns=ALL,genes=GENE_NAMES,
        seed=SEED,history=HISTORY,channels=TXNAMES,ledger=LOG_FIELDS,snapshot=TAKE,events=Endpoints.names,cuts=CUTS.tolist(),
        files={k:sha(ROOT/'src'/k) for k in ['motor_panel.py','motor_world.py','handling_trial.py','burden.h','handling.py']},
        inputs={k:sha(CA/k) for k in ['arcs.csv','reference.csv.gz','design.json']},
        shape=ASPECTS,loads=MASS_GRID,tilts=ANGLES,first_absence=264)
def filename(group,j,mode,policy,offset):
    return AREA/group/f'c{j:03d}_{mode}_{policy}_{offset:04d}.npz'
def check(meta,h,v,n,off):
    assert meta['seed']==SEED+100000*h['block']+off
    assert meta['n']==n and meta['steps']==264
    assert abs(v['end'][:,26]).max()<=70.+1.e-10 and abs(v['end'][:,27]).max()<=h['width_axis']+1.e-10
    if not h['sd']:assert abs(v['end'][:,26]).max()==0.
    if not h['sd_axis']:assert abs(v['end'][:,27]).max()==0.
    if h['alternative']==1. or h['threat']==0.:assert not v['claims'][:,:,8].any()
def run(group):
    out=AREA/group;out.mkdir(parents=True,exist_ok=True);f=out/'design.json'
    p=design(group)
    if f.exists():assert get(f)==json.loads(json.dumps(p))
    else:put(f,p)
    sig=sha(f);n=p['n'];width=p['width']
    total=n*len(p['heads'])*8
    s=None;task=None;done=0;fresh=0;t=perf_counter()
    with Meter(.75) as log,ThreadPoolExecutor(1) as pool:
        for off in range(0,n,width):
            for j,h0 in enumerate(p['heads']):
                for mode in MODES:
                    h=cell(h0,mode)
                    for policy in POLICIES:
                        target=filename(group,j,mode,policy,off);m=target.with_suffix('.json')
                        done+=width
                        if target.exists() and m.exists():
                            u=get(m);assert u['sha']==sha(target) and u['design']==sig
                            continue
                        if s is None:s=Motor()
                        log.active=target.stem
                        v,u=run_one(s,h,width,off,policy)
                        check(u,h,v,width,off)
                        u.update(design=sig,cell=j,mode=mode)
                        if task:task.result()
                        task=pool.submit(checkpointer,target,u,v)
                        if fresh==0 or done%(width*4)==0 or done==total:
                            print(group,done,total,j,mode,policy,round(u['seconds'],2),round(perf_counter()-t,2),flush=True)
                            if log.records:dump(out/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
                        fresh+=1
        if task:task.result()
        if log.records:dump(out/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
    if fresh:put(out/('meter_'+log.stamp.replace(':','-')+'.json'),dict(seconds=perf_counter()-t,fresh=fresh,stats=log.stats(),model=model()))
if __name__=='__main__':
    for g in sys.argv[1:] or ('main','stress'):run(g)
