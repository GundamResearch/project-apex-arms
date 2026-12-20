"""M14 / friction-series and fixed-budget material-response experiments."""
from plan12 import *
import execute,measure,collections,argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from monitor import Meter
from design import K
Y=RES/'gradient14';execute.R=Y;measure.OUT=Y;measure.kk.OUT=Y
PROPOSAL=ROOT/'docs/Friction14.md'
CENTRES=dict(zip('LMOPWZQXY',[.70,.75,.80,.85,.90,.95,1.,1.05,1.10]))
SEED14=list(range(1409101,1409109))
LEVELS=dict(G=0.,D06=.06,D12=.12,D18=.18,R=.24)
def settings():
    out=[]
    for i,seed in enumerate(SEED14,1):
        h=qmc.Sobol(7,scramble=True,seed=seed).random_base2(2)
        for j,v in enumerate(h,1):
            for code,mu in CENTRES.items():
                out.append(dict(case=f'{code}{4*(i-1)+j:02d}',block=i,position=j,seed=seed,code=code,centre=mu,
                    **{q:(mu if q=='traction'else C[q])+SCALES[q]*(2*float(x)-1)for q,x in zip(C,v)}))
    assert len(out)==288
    return out
def model_table():
    p=corners();out={name:p[name]for name in ['S','R','G']}
    assert K[5]==154 and K[6]==139
    for name,dose in LEVELS.items():
        a=list(p['G'][0]);a[19]=1.+float(K[6]/K[5])*dose;a[20]=1.-dose
        if name in p:assert np.allclose(a[:23],p[name][0][:23],rtol=0,atol=5e-15)
        else:out[name]=[a,p['G'][1]]
    for b,(a,opt)in out.items():
        delta=LEVELS.get(b,0.)*139
        assert abs((a[19]-1)*154-delta)<1.e-10 and abs((1-a[20])*139-delta)<1.e-10
    return out
def register():
    Y.mkdir(parents=True,exist_ok=True)
    parent=readj(OUT/'protocol.json');cases=settings();subjects=model_table()
    assert parent['cells']==corners()
    assert not set(SEED14).intersection(parent['seeds']+readj(RES/'transfer13/protocol.json')['seeds'])
    obj=dict(policy=sha(PROPOSAL),design=sha(__file__),solver=sha(Path(execute.__file__)),audit=sha(Path(measure.__file__)),
        levels=LEVELS,seeds=SEED14,centres=CENTRES,subjects=subjects,cases=cases,source=sha(OUT/'protocol.json'),engines=parent['solvers'],
        planned=dict(main=3328,check=128))
    cf=Y/'protocol.json'
    if not cf.is_file():writej(cf,obj);checkpoint('gradient14_lock',sha=sha(cf),n=3456)
    else:assert obj==readj(cf)
    table(Y/'cases.csv',cases)
    return obj
def generate():
    obj=register();start=time.perf_counter();rows=[];ode.lens0('4')
    for c in obj['cases']:
        for b,(a,opt)in obj['subjects'].items():
            if b not in ('S','R')and c['code']not in 'PQ':continue
            with tempfile.TemporaryDirectory(dir=W,prefix='dose14_')as tmp:
                opt={**opt,**{k:c[k]for k in C}}
                raw,info=ode.build_xml(a,Path(tmp),threshold=400.,**opt)
                if b=='R' and c['code']in 'PQ':
                    ref=a[:23]+obj['subjects']['G'][0][23:27]+a[27:]
                    assert raw==ode.build_xml(ref,Path(tmp),threshold=400.,**opt)[0]
            data=inspect(raw)
            assert abs(data['muscle_volume']-3.412272089296229)<1.e-8
            for side in ('Left','Right'):
                dose=LEVELS.get(b,0.)
                assert abs(data[side+'MidThighJoint']-.02205*(1+139/154*dose))<1e-10
                assert abs(data[side+'MidShankJoint']-.022625*(1-dose))<1e-10
                assert abs(data[side+'MidTarsusJoint']-.01755)<1e-10
            for arm in ('NK' if b in ('S','R')and c['code']in 'PQ'and c['position']==1 else'N'):
                blob=proc(raw,arm);key=f"{arm}_{c['case']}_{b}";dest=Y/'inputs'/key
                dest.mkdir(parents=True,exist_ok=True)
                (dest/'configuration.xml.gz').write_bytes(gzip.compress(blob,compresslevel=3,mtime=0))
                rows.append(dict(arm=arm,case=c['case'],block=c['block'],offset=c['case'][1:],body=b,key=key,dose=LEVELS.get(b),centre=c['centre'],
                   mu=c['traction'],sha256=hashlib.sha256(blob).hexdigest(),tensor_change=info.get('max_segment_tensor_rel',0.),**data))
    assert len(rows)==864
    table(Y/'inputs.csv',rows);checkpoint('gradient14_base',n=len(rows),hash=sha(Y/'inputs.csv'))
    print('M14 prepared',len(rows),'in',time.perf_counter()-start,flush=True)
def jobs():
    obj=register()
    for job in ('paired','dose','outer','half'):
        for r in readtab(Y/'inputs.csv'):
            group='half'if r['arm']=='K'else'outer'if r['case'][0]not in 'PQ'else 'paired'if r['body']in ('S','R')else'dose'
            if job!=group:continue
            for g,m in itertools.product(LAWS,AXES):
                name=g+'_'+m;key=r['key']
                yield dict(arm=r['arm'],case=r['case'],body=r['body'],us=50 if group=='half'else 100,mode=m,contact=g,
                    src=(Y/'inputs'/key).relative_to(ROOT).as_posix(),source_sha=r['sha256'],binary=(EXE/(name+'.exe')).relative_to(ROOT).as_posix(),
                    exe_sha=obj['engines'][name],trial=key+'_'+name)
def run(threads):
    plan=list(jobs());rows=[];t=time.perf_counter()
    assert len(plan)==len(set(r['trial']for r in plan))==3456
    for n,u in readj(Y/'protocol.json')['engines'].items():assert sha(EXE/(n+'.exe'))==u
    assert shutil.disk_usage(str(Y)).free>8*1024**3
    with Meter('gradient14',2.)as meter,ThreadPoolExecutor(threads)as pool:
        for job in as_completed([pool.submit(execute.solve,r)for r in plan]):
            rows.append(job.result());n=len(rows)
            meter.stage='lattice'if n<=3328 else 'half'
            if n%128==0 or n in (1,16,48):
                stats=dict(n=n,steps=sum(int(r['steps'])for r in rows),elapsed=round(time.perf_counter()-t,2))
                print('M14',stats,flush=True)
                if n%512==0:
                    table(Y/'runs.csv',sorted(rows,key=lambda z:z['trial']));checkpoint('gradient14_batch',**stats)
    table(Y/'runs.csv',sorted(rows,key=lambda z:z['trial']))
    q=dict(n=len(rows),steps=sum(int(r['steps'])for r in rows),elapsed_s=time.perf_counter()-t,workers=threads,
       complete=sum(r['complete']for r in rows),repairs=sum(r['repairs']for r in rows),nonconv=sum(r['nonconv']for r in rows))
    writej(Y/'run_summary.json',q);checkpoint('gradient14_solver',**q);print(q)
def reduce_all(threads):
    t=time.perf_counter()
    instances=readtab(Y/'inputs.csv')
    with Meter('gradient14_review',1.)as meter,ThreadPoolExecutor(threads)as pool:
        meter.stage='verification'
        d=list(pool.map(measure.control,[r['key']for r in instances]))
    # M14 uses four, rather than eight, paired offsets per scramble.
    for (flag,win,series,_,_),ex in zip(d,instances):
        assert flag['cell']==ex['body'] and flag['case']==ex['case']and flag['arm']==ex['arm']
        for q in [flag,*win,*series]:q['block']=int(ex['block']);q['mu']=float(ex['mu']);q['centre']=float(ex['centre']);q['offset']=int(ex['offset'])
    flags,wins,series,links,checks=zip(*d)
    rv=Y/'review'
    table(rv/'cells.csv',flags)
    for name,records in [('windows',wins),('endpoints',series),('paths',links),('kkt',checks)]:
        y=[q for group in records for q in group]
        if y:table(rv/(name+'.csv'),y)
        if name=='endpoints':meta=y
    mx=None
    if y:
        mx={k:max(r[k]for r in y)for k in ['before','fixed','err_native','bvls','delta','symmetry','K','b','free','frozen']}
        assert mx['fixed']<5.e-11 and mx['err_native']<1.e-9 and mx['bvls']<1.e-7 and max(mx[k]for k in ['delta','symmetry','K','b','free','frozen'])<1.e-6,mx
    status=dict(cells=len(flags),trials=len(meta),steps=sum(r['steps']for r in meta),seconds=sum(r['observed_s']for r in meta),complete=sum(r['complete']for r in meta),
        checked=len(y),maxima=mx,nonconv=sum(r['nonconv']for r in meta),route=sum(r['route']for r in meta),axis_gap=max(r['axis_gap']for r in flags),
        paths=sum(len(r)for r in links),elapsed=time.perf_counter()-t)
    assert status['trials']==3456 and status['steps']==readj(Y/'run_summary.json')['steps']
    writej(rv/'summary.json',status);checkpoint('gradient14_review',**status);print(status,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=29);p.add_argument('stage',choices=['generate','run','audit','all'])
    a=p.parse_args()
    if a.stage in ('generate','all'):generate()
    if a.stage in ('run','all'):run(a.threads)
    if a.stage in ('audit','all'):reduce_all(min(5,a.threads))
