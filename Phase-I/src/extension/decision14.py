"""Z14. A transfer test of a frozen worst-shortfall decision under unknown stress and terrain."""
from plan12 import *
from concurrent.futures import ThreadPoolExecutor,as_completed
from monitor import Meter
import execute,measure,plan13 as t,recovery,argparse
sys.path.insert(0,str(ROOT/'publication/source'))
import decision
HERE=RES/'decision14';A=RES/'gradient14';U=RES/'coverage14'
execute.R=HERE;measure.OUT=HERE;measure.kk.OUT=HERE
recovery.DST=RES/'disk_recovery/Z14'
def register():
    args=readj(A/'protocol.json');u=readj(U/'protocol.json');selected=readj(t.T/'selection.json')
    assert selected['S']==23 and selected['R']==104
    assert u['design']['dose']==.08790095610605263
    seeds=list(range(1412101,1412109))
    earlier={v for p in (A,OUT,t.T) for v in readj(p/'protocol.json')['seeds']}
    assert earlier.isdisjoint(seeds)
    case=[c for i,v in enumerate(seeds,1) for c in t.perturb(v,1,i)]
    assert len(case)==32
    assert not any(tuple(c[k]for k in C)==tuple(d[k]for k in C) for c in case for d in args['cases'])
    files=[__file__,decision.__file__,t.__file__,execute.__file__,measure.__file__,recovery.__file__,ode.__file__,ROOT/'src/control_patch.py']
    cfg=dict(engines=args['engines'],seeds=seeds,selected=sha(t.T/'selection.json'),parents=[sha(p/'protocol.json')for p in (A,U,t.T)],
        policy=sha(ROOT/'docs/Decision14.md'),cases=case,upper=1792,
        scripts={p.name:sha(p)for p in map(Path,files)},vectors=[23,104])
    dst=HERE/'protocol.json'
    if dst.exists():assert cfg==readj(dst)
    else:writej(dst,cfg);checkpoint('Z14_lock',fingerprint=sha(dst),n=1792)
    return cfg
def generate():
    lock=register();ode.lens0('4')
    m=readj(A/'protocol.json');u=readj(U/'protocol.json')
    subjects={**m['subjects'],'U':u['body']};assert set(subjects)==set(decision.B)
    levels={**m['levels'],'S':0.,'U':u['design']['dose']}
    rows=[];span=time.perf_counter()
    for c in lock['cases']:
        for b in decision.B:
            a,opts=subjects[b];p=levels[b]
            with tempfile.TemporaryDirectory(dir=W,prefix='z14_')as td:
                xml,detail=ode.build_xml(a,Path(td),threshold=400.,**{**opts,**{k:c[k]for k in C}})
                for i in lock['vectors']:
                    tree=ET.ElementTree(ET.fromstring(xml));t.apply(tree,t.controls_bank[i]);alt=ode.to_bytes(tree)
                    if c['case']=='P01':
                        verify=ode.build_xml(a,Path(td),threshold=400.,drive=t.controls_bank[i],**{**opts,**{k:c[k]for k in C}})[0]
                        assert verify==alt
                    cell=b+'v%03d'%i;key='N_'+c['case']+'_'+cell
                    dest=HERE/'inputs'/key/'configuration.xml.gz';dest.parent.mkdir(exist_ok=True,parents=True)
                    if dest.is_file():assert gzip.decompress(dest.read_bytes())==alt
                    else:dest.write_bytes(gzip.compress(alt,compresslevel=4,mtime=0))
                    stat=inspect(alt)
                    for side in ('Left','Right'):
                        assert abs(stat[side+'MidThighJoint']/.02205-1.-139/154*p)<1e-10
                        assert abs(stat[side+'MidShankJoint']/.022625-1.+p)<1e-10
                        assert abs(stat[side+'MidTarsusJoint']-.01755)<1e-10
                    assert abs(stat['muscle_volume']-3.412272089296229)<1e-8
                    rows.append(dict(key=key,arm='N',case=c['case'],block=c['block'],position=c['position'],body=cell,vector=i,model=b,
                       dose=p,mu=c['traction'],base=t.digest(xml),sha256=t.digest(alt),**stat))
    assert len(rows)==len({r['sha256']for r in rows})==448
    table(HERE/'cases.csv',lock['cases']);table(HERE/'inputs.csv',rows)
    spec=dict(inputs=sha(HERE/'inputs.csv'),cases=sha(HERE/'cases.csv'),n=4*len(rows))
    if (HERE/'schedule.json').is_file():assert spec==readj(HERE/'schedule.json')
    else:writej(HERE/'schedule.json',spec);checkpoint('Z14_inputs',**spec)
    print('Z14',len(rows),'input sets ready in',time.perf_counter()-span,flush=True)
def choose():
    lock=register()
    src=[]
    for c in sorted(set(r['case'] for r in readj(A/'protocol.json')['cases'] if r['code']in 'PQ')):
        for b in decision.B:
            files=[(U if b=='U'else A)/'runs'/('N_'+c+'_'+b+'_'+l+'_'+j)/'meta.json' for l,j in itertools.product(LAWS,AXES)]
            raw=[readj(p)for p in files]
            assert len({r['config']for r in raw})==1
            assert all(r['body']==b and r['arm']=='N'and r['case']==c and r['us']==100 for r in raw)
            peak=max(r[f'peak{i}'] for r in raw for i in range(6))
            valid=all(r['complete'] and r['min_z']>=2 and r['max_sin_pitch']<.38 and r['min_vx']>0 and r['max_abs_y']<=1.05 and abs(r['mean_mps']/5.56-1.)<=.03 and not r['nonconv']and not r['route'] for r in raw)
            assert max(r['peak']for r in raw)==peak and all(r['comparable']for r in raw)==valid
            src.append(dict(arm='N',case=c,block=(int(c[1:])-1)//4+1,cell=b,comparable=int(valid),peak=peak))
    sample=decision.screened(src)
    out=decision.reference(sample);dest=HERE/'choice.json'
    if dest.exists():assert readj(dest)==out
    else:
        assert not (HERE/'runs').exists()
        table(HERE/'training.csv',sample);writej(dest,out)
        checkpoint('Z14_choice',fingerprint=sha(dest),winner=out['reference']['selected'],digest=out['digest'])
    print('Frozen choice',out['reference']['selected'],out['reference']['worst'],out['reference']['mean'],flush=True)
    return out

def solve(workers):
    choose()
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
    with Meter('decision14',2.)as meter,ThreadPoolExecutor(workers)as pool:
        meter.stage='challenge'
        for f in as_completed([pool.submit(execute.solve,j)for j in plan]):
            out.append(f.result())
            if len(out)%512==0:
                table(HERE/'runs.csv',sorted(out,key=lambda z:z['trial']))
                checkpoint('Z14_batch',n=len(out),steps=sum(int(r['steps'])for r in out))
            if len(out)%128==0 or len(out) in (1,32):print('Z14',len(out),sum(int(r['steps'])for r in out),round(time.perf_counter()-t0,1),flush=True)
    table(HERE/'runs.csv',sorted(out,key=lambda z:z['trial']))
    v=dict(n=len(out),steps=sum(int(q['steps'])for q in out),elapsed_s=time.perf_counter()-t0,complete=sum(q['complete']for q in out),
           workers=workers,repairs=sum(q['repairs']for q in out),nonconv=sum(q['nonconv']for q in out))
    writej(HERE/'run_summary.json',v);checkpoint('Z14_run',**v);print(v,flush=True)
def audit(workers):
    lock=register();base=readtab(HERE/'inputs.csv');t0=time.perf_counter()
    with Meter('decision14_review',1.)as meter,ThreadPoolExecutor(min(workers,4))as pool:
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
    retry=dict(group='decision',rows=info,n=len(info),steps=sum(q['steps']for q in info))
    writej(RES/'disk_recovery/replica.json',retry)
    v=dict(cells=len(stat),trials=len(reports),steps=sum(q['steps']for q in reports),seconds=sum(q['observed_s']for q in reports),
        complete=sum(r['complete']for r in reports),checked=len(y),maxima=mx,nonconv=len(problems),paths=sum(len(r)for r in paths),
        axis_gap=max(r['axis_gap']for r in stat),route=sum(r['route']for r in reports),elapsed=time.perf_counter()-t0)
    assert v['steps']==readj(HERE/'run_summary.json')['steps']
    writej(rv/'summary.json',v);checkpoint('Z14_audit',**v);print(v,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['register','generate','choose','run','audit','all'])
    p.add_argument('--threads',type=int,default=6);op=p.parse_args()
    if op.mode=='choose':choose()
    if op.mode=='register':print(register()['upper'])
    if op.mode in ('generate','all'):generate()
    if op.mode in ('run','all'):solve(op.threads)
    if op.mode in ('audit','all'):audit(op.threads)
