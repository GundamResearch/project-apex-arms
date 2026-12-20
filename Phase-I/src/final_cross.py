"""Complete product of previously selected heads and the positive-clearance leg family.
Nominal conditions are discovery data. No result of respace_holdout is read here.
"""
from common import *
import factorial as fx, respace_check as rc, tc_holdout as tc, clearance_tests as ct, assembly, feedback as fb
from argparse import ArgumentParser
import itertools
OUT=RES/'final_cross'
PAIRS={'P00':{'traction':.85},'Q00':{'traction':1.}}
PROT=ROOT/'docs/末轮装配.md'
def heads():
    z=readj(RES/'jaw_joint/genomes.json')|readj(RES/'pressure/genomes.json')
    assert len(z)==28
    return {('H0' if k=='Stan' else k):np.array(a) for k,a in z.items()}
def panel():
    pop=heads()
    legs={'Stan':(fx.X0.copy(),dict(tensor_fraction=.5))}
    legs.update({k.split('-')[0]:v for k,v in rc.panel().items()})
    allcodes={};genomes={};table0=[]
    for leg,(b,opt) in legs.items():
        for h,y in pop.items():
            k=leg+'-'+h
            a=y.copy()
            a[19:22]=b[19:22];a[27:]=b[27:]
            q=fx.evaluate(a,detail=True)
            assert abs(q['mass']-fx.M0)<1.e-7
            assert abs(q['bite']-fx.evaluate(y)['bite'])<1.e-7
            A=(a,opt);genomes[k]=A
            table0.append(dict(key=k,leg=leg,head=h,kg=q['mass'],min_checks=min(q['checks'][:5]+q['checks'][6:]),bite=q['bite']))
    for k,(a,opt) in rc.panel().items():assert np.array_equal(genomes[k][0],a),(k,genomes[k][0]-a)
    assert len(genomes)==140
    return genomes,table0
def plan():
    OUT.mkdir(exist_ok=True);fx.lens0('4')
    allcodes,rows=panel();ref={};subjects={};alias={}
    for i,(k,x) in enumerate(allcodes.items()):
        codes=tuple(assembly.xml_digest(x,c) for c in PAIRS)
        v=ref.setdefault(codes,k)
        assert v.split('-')[0]==k.split('-')[0]
        if k==v:subjects[k]=x
        alias[k]=v
        rows[i].update(representative=v,hash_p=codes[0],hash_q=codes[1])
    print('xml',len(subjects),len(alias),'min',min(q['min_checks'] for q in rows),flush=True)
    table(OUT/'aliases.csv',rows)
    assert len(set(r['hash_p'] for r in rows))==len(set(r['hash_q'] for r in rows))==len(subjects)
    assert len(set(sum(k.startswith(leg+'-') for k in subjects) for leg in ['Stan','RC3A','RC3B','RC5A','RC5B']))==1
    protocol=dict(subjects=subjects,aliases=alias,heads=list(heads()),cases=PAIRS,
        code=sha(OUT/'aliases.csv'),rules=sha(PROT),seeds=list(range(718501,718509)),n=len(subjects)*16,
        origin=sha(RES/'respace/selection.json'),controls=['S4','G19'])
    p=OUT/'protocol.json'
    if p.exists():assert readj(p)==json.loads(json.dumps(protocol,default=pyval))
    else:
        writej(p,protocol);checkpoint('final_cross_plan',sha=sha(p),n=protocol['n'])
    return subjects,rows
def run(threads,only):
    t=time.perf_counter();pool,aliases=plan()
    if only:return
    ct.OUT=OUT;tc.OUT=OUT
    fb.set_reference()
    groups,steps=ct.movements(PAIRS,pool,threads,False,'final_cross',True)
    src={r['key']:r for r in aliases}
    for r in groups:
        row=src[r['key']]
        r['hash']=row['hash_'+r['arm'].lower()]
        for g,m in itertools.product(tc.ARMS,tc.MODES):
            tag=tc.tag(r['key'],r['case'],g,m)
            assert tc.digest(OUT/'ode'/tag)==r['hash'] and readj(OUT/'G19'/tag/'meta.json')['source_hash']==r['hash']
    repeats,paths,shafts=tc.confirm(0,groups,threads)
    bykey={(r['key'],r['control'],r['case'],r['ground']):r for r in paths}
    for r in groups:
        r['lost']=sum(bykey[r['key'],r['control'],r['case'],g]['lost_clearance'] for g in tc.ARMS) if r['qualified'] else ''
        r['strict']=r['stable'] and not r['lost']
    table(OUT/'paired.csv',groups)
    if repeats:
        table(OUT/'recapture.csv',repeats);table(OUT/'routes.csv',paths);table(OUT/'shafts.csv',shafts)
    sr=dict(primary_solves=len(groups)*4,primary_steps=steps,groups=len(groups),qualified=sum(r['qualified'] for r in groups),
        stable=sum(r['stable'] for r in groups),strict=sum(r['strict'] for r in groups),nonconv=sum(r['nonconv'] for r in groups),
        recaptures=len(repeats),recapture_steps=sum(r['steps'] for r in repeats),route_evaluations=sum(r['n_paths'] for r in paths),
        elapsed=time.perf_counter()-t,protocol=sha(OUT/'protocol.json'))
    writej(OUT/'summary.json',sr);checkpoint('final_cross',**sr);print(sr)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--threads',type=int,default=6);p.add_argument('--plan',action='store_true')
    args=p.parse_args();run(args.threads,args.plan)
