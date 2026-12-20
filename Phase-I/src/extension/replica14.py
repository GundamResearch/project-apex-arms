"""C14. A second-panel challenge of D06 predicted after F12 and before M14.
Reuses the verified integration and audit code without modifying the primary output trees."""
from plan12 import *
from concurrent.futures import ThreadPoolExecutor,as_completed
from monitor import Meter
import execute,measure,plan13 as t,recovery,argparse
HERE=RES/'replica14';A=RES/'gradient14'
execute.R=HERE;measure.OUT=HERE;measure.kk.OUT=HERE
recovery.DST=RES/'disk_recovery/C14'
def register():
    pick=readj(RES/'inverse14/commitment.json')
    assert pick['selected']=='D06'
    parent=readj(A/'protocol.json')
    assert pick['m14']==sha(A/'protocol.json')
    conf=dict(forecast=sha(RES/'inverse14/commitment.json'),body=parent['subjects']['D06'],t13=sha(t.T/'protocol.json'),
        m14=pick['m14'],engines=parent['engines'],policy=sha(ROOT/'docs/Replication14.md'),
        scripts={p.name:sha(p)for p in map(Path,[__file__,t.__file__,execute.__file__,measure.__file__,recovery.__file__])},
        groups=dict(S4=64,fromS=16,fromR=16,K=16),upper=448)
    lock=HERE/'protocol.json'
    if lock.exists():assert conf==readj(lock)
    else:
        writej(lock,conf)
        checkpoint('C14_lock',fingerprint=sha(lock),**conf['groups'])
    return conf
def generate():
    lock=register();ode.lens0('4')
    test=readj(t.T/'protocol.json')['settings']['test'];chosen=readj(t.T/'selection.json')
    m14=readj(A/'protocol.json');bodies=m14['subjects'];levels=m14['levels']
    assert levels['D06']==.06
    rows=[];mapping=[];base={};memo={}
    for arm,cases in [('N',test),('K',[c for c in m14['cases']if c['code']in 'PQ'and c['position']==1])]:
        for c in cases:
            roles={'S4':0}
            if arm=='N' and c['position']==1:roles.update(fromS=chosen['S'],fromR=chosen['R'])
            def body_xml(b):
                a,opts=bodies[b]
                env={k:c[k]for k in C}
                with tempfile.TemporaryDirectory(dir=W,prefix='c14_')as tmp:
                    raw,_=ode.build_xml(a,Path(tmp),threshold=400.,**{**opts,**env})
                return raw
            stan,proposed=body_xml('S'),body_xml('D06')
            if arm=='N':
                ref=t.T/'base/test'/(c['case']+'_S')/'configuration.xml.gz'
                assert gzip.decompress(ref.read_bytes())==stan
            else:
                for key,blob in [('K_'+c['case']+'_S',proc(stan,'K')),('N_'+c['case']+'_D06',proposed)]:
                    assert gzip.decompress((A/'inputs'/key/'configuration.xml.gz').read_bytes())==blob
            def set_policy(blob,i):
                if i==0:return proc(blob,arm)
                tree=ET.ElementTree(ET.fromstring(blob));t.apply(tree,t.controls_bank[i])
                return ode.to_bytes(tree)
            for name,i in roles.items():
                cell='D06v%03d'%i;key=arm+'_'+c['case']+'_'+cell
                alt=set_policy(proposed,i);src=set_policy(stan,i)
                if arm=='N':assert src==t.material('test',c['case'],'S',i,'N')
                mapping.append(dict(arm=arm,case=c['case'],block=c['block'],cell=cell,role=name,key=key,vector=i,
                   reference=t.digest(src),candidate=t.digest(alt)))
                if key in memo:assert memo[key]==t.digest(alt);continue
                memo[key]=t.digest(alt)
                dest=HERE/'inputs'/key;dest.mkdir(parents=True,exist_ok=True)
                dest=dest/'configuration.xml.gz'
                if dest.is_file():assert gzip.decompress(dest.read_bytes())==alt
                else:dest.write_bytes(gzip.compress(alt,compresslevel=4,mtime=0))
                stat=inspect(alt)
                assert abs(stat['RightMidShankJoint']/.022625-.94)<1e-10
                assert abs(stat['LeftMidThighJoint']/.02205-1-8.34/154)<1e-10
                assert abs(stat['muscle_volume']-3.412272089296229)<1.e-8
                rows.append(dict(key=key,arm=arm,case=c['case'],block=c['block'],body=cell,vector=i,sha256=memo[key],**stat))
    assert len(mapping)==112 and len(rows)==80+(len({0,chosen['S'],chosen['R']})-1)*16
    for fname,z in [('roles',mapping),('inputs',rows)]:table(HERE/(fname+'.csv'),z)
    spec=dict(roles=sha(HERE/'roles.csv'),inputs=sha(HERE/'inputs.csv'),chosen=chosen,logical=len(mapping)*4,n=len(rows)*4)
    if (HERE/'schedule.json').is_file():assert spec==readj(HERE/'schedule.json')
    else:writej(HERE/'schedule.json',spec);checkpoint('C14_inputs',**spec)
    print(spec,flush=True)
def solve(workers):
    lock=register();inputs=readtab(HERE/'inputs.csv');plan=[]
    assert sha(HERE/'inputs.csv')==readj(HERE/'schedule.json')['inputs']
    for name,digest in lock['engines'].items():assert sha(EXE/(name+'.exe'))==digest
    for a in inputs:
        for g,m in itertools.product(LAWS,AXES):
            name=g+'_'+m;key=a['key']
            plan.append(dict(arm=a['arm'],case=a['case'],body=a['body'],us=50 if a['arm']=='K'else 100,mode=m,contact=g,
             src=(HERE/'inputs'/key).relative_to(ROOT).as_posix(),source_sha=a['sha256'],binary=(EXE/(name+'.exe')).relative_to(ROOT).as_posix(),
             exe_sha=lock['engines'][name],trial=key+'_'+name))
    assert len(plan)==readj(HERE/'schedule.json')['n'] and shutil.disk_usage(str(HERE)).free>6*2**30
    t0=time.perf_counter();out=[]
    with Meter('replica14',2.)as meter,ThreadPoolExecutor(workers)as pool:
        meter.stage='challenge'
        for f in as_completed([pool.submit(execute.solve,j)for j in plan]):
            out.append(f.result())
            if len(out)%32==0 or len(out)==1:print('C14',len(out),sum(int(r['steps'])for r in out),round(time.perf_counter()-t0,1),flush=True)
    table(HERE/'runs.csv',sorted(out,key=lambda z:z['trial']))
    v=dict(n=len(out),steps=sum(int(q['steps'])for q in out),elapsed_s=time.perf_counter()-t0,complete=sum(q['complete']for q in out),
           workers=workers,repairs=sum(q['repairs']for q in out),nonconv=sum(q['nonconv']for q in out))
    writej(HERE/'run_summary.json',v);checkpoint('C14_run',**v);print(v,flush=True)
def audit(workers):
    lock=register();base=readtab(HERE/'inputs.csv');t0=time.perf_counter()
    with Meter('replica14_review',1.)as meter,ThreadPoolExecutor(min(workers,4))as pool:
        meter.stage='verify'
        posts=list(pool.map(measure.control,[v['key']for v in base]))
        for (cell,wins,trials,paths,checks),old in zip(posts,base):
            assert old['body']==cell['cell']and old['arm']==cell['arm']and old['case']==cell['case']
            for r in [cell,*wins,*trials]:r['block']=int(old['block'])
        stat,wins,trials,paths,systems=zip(*posts)
        rv=HERE/'review';table(rv/'cells.csv',stat)
        reports=[q for values in trials for q in values];table(rv/'endpoints.csv',reports)
        for name,s in [('windows',wins),('paths',paths),('kkt',systems)]:
            y=[item for inner in s for item in inner]
            if y:table(rv/(name+'.csv'),y)
        mx=None
        if y:
            mx={k:max(r[k]for r in y)for k in ['before','fixed','err_native','bvls','delta','symmetry','K','b','free','frozen']}
            assert mx['fixed']<5e-11 and mx['err_native']<1e-9 and mx['bvls']<1e-7 and max(mx[k]for k in ['delta','symmetry','K','b','free','frozen'])<1e-6
        problems=[(HERE,'_'.join([r['arm'],r['case'],r['cell'],r['law'],r['axis']]),10.)for r in reports if r['nonconv']]
        meter.stage='diagnostic'
        info=list(pool.map(recovery.check,itertools.product(problems,['passive','extended'])))
    retry=dict(group='replica',rows=info,n=len(info),steps=sum(q['steps']for q in info))
    writej(RES/'disk_recovery/replica.json',retry)
    v=dict(cells=len(stat),trials=len(reports),steps=sum(q['steps']for q in reports),seconds=sum(q['observed_s']for q in reports),
        complete=sum(r['complete']for r in reports),checked=len(y),maxima=mx,nonconv=len(problems),paths=sum(len(r)for r in paths),
        axis_gap=max(r['axis_gap']for r in stat),route=sum(r['route']for r in reports),elapsed=time.perf_counter()-t0)
    assert v['steps']==readj(HERE/'run_summary.json')['steps']
    writej(rv/'summary.json',v);checkpoint('C14_audit',**v);print(v,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','generate','run','audit','all'])
    p.add_argument('--threads',type=int,default=6);op=p.parse_args()
    if op.mode=='register':print(register()['upper'])
    if op.mode in ('generate','all'):generate()
    if op.mode in ('run','all'):solve(op.threads)
    if op.mode in ('audit','all'):audit(op.threads)
