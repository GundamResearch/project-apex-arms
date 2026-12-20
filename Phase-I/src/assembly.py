"""New head and leg cross. Check exact input hashes before reusing an intra-jaw ablation."""
from common import *
import factorial as fx,feedback as fb,feedback_cross as fc,path_audit as pa,clearance_tests as ct
from monitor import Meter
from argparse import ArgumentParser
import tempfile,gzip,hashlib,ode
OUT=RES/'assembly'
PAIRS={'P00':{'traction':.85},'Q00':{'traction':1.}}
HEADS=('H0','C2','H1','X1','X2','J1','J5','J6')
LEGS=('Stan','F20','NR30','SCC','MD3')
def variants():
    heads=readj(RES/'jaw_joint/genomes.json')|readj(RES/'pressure/genomes.json')
    heads['H0']=heads['Stan']
    legs=fx.animals();legs['NR30']=fx.solutions()['NR30']
    for q,key in [('clearance','SCC'),('medulla','MD3')]:
        z=readj(RES/q/'plans.json')[key]
        legs[key]=np.array(z['a']),dict(bitmap_file=key,tensor_fraction=.5,bitmap_hash=z['sha'])
    def combined(leg,head):
        l,opt=legs[leg]
        a=np.array(heads[head]);a[19:22]=l[19:22];a[27:]=l[27:]
        q=fx.evaluate(a,detail=True)
        assert abs(q['mass']-fx.M0)<1.e-7 and min(q['checks'][:5]+q['checks'][6:])>=1-1.e-9
        assert abs(q['bite']-fx.evaluate(np.array(heads[head]))['bite'])<1e-6
        return a,opt
    pool={u+'-'+v:combined(u,v) for u in LEGS for v in HEADS}
    equiv={leg+'-'+v:(leg+'-'+u,combined(leg,v)) for leg in LEGS for u,names in [('H0',['D1','D2','D3','D4']+['T'+str(i) for i in range(1,7)]),('J1',['H3','J4'])] for v in names}
    return pool,equiv
def xml_digest(A,case):
    with tempfile.TemporaryDirectory(dir=W) as td:
        a,opt=A
        raw,_=ode.build_xml(a,Path(td),**opt,**PAIRS[case],threshold=400.)
        return hashlib.sha256(raw).hexdigest()
def plan():
    OUT.mkdir(exist_ok=True)
    pool,equiv=variants();ode.lens0('4')
    q=[];al=[]
    for test in PAIRS:
        ref={k:xml_digest(a,test) for k,a in pool.items()}
        assert len(set(ref.values()))==len(pool)
        for name,(base,a) in equiv.items():
            h=xml_digest(a,test)
            assert h==ref[base],(base,name,test)
            al.append(dict(alias=name,reuse=base,case=test,sha256=h))
        for k,d in ref.items():
            q.append(dict(key=k,case=test,sha256=d))
    table(OUT/'xml.csv',q);table(OUT/'aliases.csv',al)
    d=dict(heads=HEADS,legs=LEGS,genomes=pool,aliases=equiv,cases=PAIRS,policy=sha(ROOT/'docs/头肢装配验证.md'),xml=sha(OUT/'xml.csv'))
    writej(OUT/'protocol.json',d)
    checkpoint('assembly_locked',n=len(q)*8,n_alias_xmls=len(al),protocol=sha(OUT/'protocol.json'))
    return pool
def run(n):
    p=plan()
    xml={(r['key'],r['case']):r['sha256'] for r in readtab(OUT/'xml.csv')}
    jobs=[];plus=[];t=time.perf_counter()
    for test,extra in PAIRS.items():
        for key,(a,kw) in p.items():
            for fr in ('box','disk'):
                for m in fx.MODES:
                    tag=f'{key}_{test}_{fr}_{m}'
                    opts={**kw,**extra,'solver':m,'threshold':400.,'contact_model':fr}
                    keep=m=='local'
                    jobs.append((a,tag,OUT/'ode',10.,50 if keep else 0,opts))
                    plus.append((key,test,fr,m,4.,.04,.050,.024,.10,OUT/'G19',keep,OUT/'ode'/tag,fb.BASE_T))
    with Meter('assembly',.4) as mon:
        mon.stage='open';op=fx.group_jobs(jobs,OUT/'open.csv',n)
        for r in op:
            key,case,fr,m=r['tag'].split('_')
            raw=gzip.decompress((OUT/'ode'/r['tag']/'configuration.xml.gz').read_bytes())
            assert hashlib.sha256(raw).hexdigest()==xml[key,case]
        fb.set_reference();mon.stage='closed'
        cl=fb.execute(plus,OUT/'closed.csv',n)
        assert len(cl)==len(op)==320
        for r in cl:
            key,case,fr,m=r['tag'].split('_')
            assert r['source_hash']==xml[key,case]
        fc.export(cl)
        for r in cl:r['pass']=r['structural']
        pairs=[]
        assert not any(r.get('cone_nonconv',0) for r in op+cl)
        for mode,runs in [('S4',op),('G19',cl)]:
            byid={r['tag']:r for r in runs}
            ordered=[byid[j[1]] for j in jobs]
            v=fx.combine(ordered,fx.cases()[1])
            for row in v:
                row.update(control=mode)
            pairs+=v
        table(OUT/'pairs.csv',pairs)
        ct.OUT=OUT
        mon.stage='spatial'
        records=ct.spatial(pairs)
    comp=[]
    for leg in LEGS:
        for head in HEADS:
            g=[r for r in pairs if r['leg']==leg and r['head']==head]
            assert len(g)==4
            comp.append(dict(leg=leg,head=head,n=len(g),complete=sum(r['complete'] for r in g),qualified=sum(r['qualified'] for r in g),
                 no_new=sum(r['qualified'] and r['no_new'] for r in g),stable=sum(r['qualified'] and r['no_worsening'] for r in g),
                 names='|'.join(r['case']+'_'+r['control'] for r in g if r['qualified'])))
    table(OUT/'summary.csv',comp)
    d=dict(trials=len(jobs)*2,steps=int(sum(r['steps'] for r in op+cl)),groups=len(pairs),qualified=sum(r['qualified'] for r in pairs),
          complete=sum(r['complete'] for r in pairs),qualified_no_new=sum(r['no_new'] and r['qualified'] for r in pairs),
          stable=sum(r['no_worsening'] and r['qualified'] for r in pairs),npaths=sum(r['n_paths'] for r in records),
          seconds=time.perf_counter()-t,xml=sha(OUT/'xml.csv'),protocol=sha(OUT/'protocol.json'))
    writej(OUT/'summary.json',d);checkpoint('assembly_checked',**d);print(d)
if __name__=='__main__':
    ap=ArgumentParser();ap.add_argument('--plan',action='store_true');ap.add_argument('--threads',type=int,default=16)
    a=ap.parse_args()
    if a.plan:plan()
    else:run(a.threads)
