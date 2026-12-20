"""Matched ten-second validation of paired training on a new family of calibrated masks."""
from robust_loads import RB,KEYS,BONES
from challenges import *
from paired_control import CTR,DIM
from ode import lens0
TR=RB/'tests'
def solutions():
    ans={}
    for name,card in readj(RB/'plans.json').items():
        a=np.array(card['a']);q=evaluate(a,detail=True);assert np.max(abs(np.array(q['area'])-card['area']))<1.e-8
        # q['checks'][5] assumes unmodified source bending masks. Its safety estimate is recorded,
        # even when negative, but the modified raster is evaluated directly by the ODE.
        assert min(q['checks'][:5]+q['checks'][6:])>=1.-1.e-9
        ans[name]=(a,dict(bitmap_file=name,tensor_fraction=.5,bitmap_hash=card['sha']))
    return ans
def challenge():
    sel=readj(CTR/'selection.json')['neutral']
    drives=readtab(CTR/'control_vectors.csv')
    return {'nominal':{},'inertia0':dict(tensor_fraction=0.),'inertia1':dict(tensor_fraction=1.),
        **{k:TESTS[k] for k in ['dt050','dt125','mu095','mu085','drive0995','fast_template']},
        **{'ctrl%03d'%j:dict(drive=[float(drives[j][f'c{k}']) for k in range(DIM)]) for j in sel}}
def summarize(runs):
    pairs=[]
    for k in range(0,len(runs),4):
        p,l,d,e=runs[k:k+4]
        name,test,kind,m=p['tag'].split('_')
        assert kind=='box' and m=='published'
        assert e['tag']==name+'_'+test+'_disk_local'
        a,b=bool(p['pass'] and l['pass']),bool(d['pass'] and e['pass'])
        if test.startswith('ctrl'):
            a=a and abs(l['mean_mps']/5.56-1)<=.03;b=b and abs(e['mean_mps']/5.56-1)<=.03
        pairs.append(dict(animal=name,test=test,neutral=test.startswith('ctrl'),passed_box=a,passed_disk=b,passed_all=a and b,
             box_t=min(p['time_s'],l['time_s']),disk_t=min(d['time_s'],e['time_s']),box_complete=p['completed'] and l['completed'],disk_complete=d['completed'] and e['completed'],
             box_early=p['reason'],disk_early=d['reason'],published_box=p['peak_MPa'],local_box=l['peak_MPa'],published_disk=d['peak_MPa'],local_disk=e['peak_MPa'],
             box_max=max(p['peak_MPa'],l['peak_MPa']),disk_max=max(d['peak_MPa'],e['peak_MPa']),nonconv=d['cone_nonconv']+e['cone_nonconv'],
             box_mps=l['mean_mps'],disk_mps=e['mean_mps'],box_cost=l['mechanical_COT'],disk_cost=e['mechanical_COT']))
    table(TR/'comparisons.csv',pairs)
    stats=[]
    for name in solutions():
        for arm,tests in [('controller',lambda q:q['neutral']),('inertia',lambda q:q['test'].startswith('inertia')),('challenge',lambda q:not q['neutral'] and not q['test'].startswith('inertia'))]:
            q=[a for a in pairs if a['animal']==name and tests(a)]
            if not q:continue
            stats.append(dict(animal=name,arm=arm,n=len(q),box=sum(a['passed_box'] for a in q),disk=sum(a['passed_disk'] for a in q),both=sum(a['passed_all'] for a in q),nonconv=sum(a['nonconv']>0 for a in q)))
    table(TR/'groups.csv',stats)
    return pairs
def main():
    pool=solutions()
    TR.mkdir(exist_ok=True)
    start=time.perf_counter()
    lens0('4')
    cases=challenge();jobs=[]
    # fast_template: use token fast to keep tags unambiguous
    for test,perturb in cases.items():
        for name,(a,opt) in pool.items():
            for how in ['box','disk']:
                for mode in MODES:
                    tag='_'.join([name,test.replace('fast_template','fast'),how,mode])
                    params=dict(**opt,contact_model=how,threshold=400.,solver=mode)
                    params.update(perturb)
                    jobs.append((a,tag,TR/'ode',10.,50 if test=='nominal' else 0,params))
    cut=len(pool)*4
    with Meter('robust_valid',.45) as mon:
        mon.stage='nominal'
        rows=group_jobs(jobs[:cut],TR/'nominal.csv',16)
        summarize(rows)
        checkpoint('robust_nominal',n=len(rows),seconds=time.perf_counter()-start)
        mon.stage='cross'
        rows+=group_jobs(jobs[cut:],TR/'extras.csv',16)
    table(TR/'runs.csv',rows,keys=list(dict.fromkeys(k for r in rows for k in r)))
    pairs=summarize(rows)
    state=dict(n=len(rows),steps=int(sum(r['steps'] for r in rows)),paired=len(pairs),nonconv=sum(r['nonconv']>0 for r in pairs),
        passed_box=sum(r['passed_box'] for r in pairs),passed_disk=sum(r['passed_disk'] for r in pairs),passed_both=sum(r['passed_all'] for r in pairs),seconds=time.perf_counter()-start)
    writej(TR/'summary.json',state);checkpoint('robust_replay',**state);print(state)
if __name__=='__main__':main()