"""Paired traction contrast, fixed R25 and X31."""
from study27 import *
import study31 as cohort31
import motion33 as mt
import study33,plan13,study40
import study27 as source27
import freeze31 as source31
from freeze31 import fixed31,NAMES31
DATA48=OUT/'live48'
DESIGNS48=('R25','X31')
L31=np.array([.000090,.005,.005,.008])
def path48(s):return DATA48/'inputs'/s/'configuration.xml.gz'
def bind48():
    source27.fixed27=fixed31
    source27.NAMES27.update(NAMES31)
    source27.NAMES27=dict(source27.NAMES27,C=(0,0,0),R25=(0,0,0))
    mt.path24=path48
    mt.L=L31
    mt.cache33=cache48
def cache48():
    d=Path(os.environ['APEX_RND'])/'transient48'
    d.mkdir(exist_ok=True,parents=True)
    return d
def alter31(raw,b,f):return source27.alter27(raw,b,f)
def settings48():
    out=[]
    for block in range(1,9):
        seed=48121600+block
        for pos,x in enumerate(qmc.Sobol(len(COLUMNS),scramble=True,seed=seed).random_base2(1),1):
            for name,mu in [('P',.875),('Q',.975)]:
                c=f'{name}{2*(block-1)+pos:02d}'
                r=CENTER.copy();r[0]=mu
                v=r+np.array(list(base.SCALES.values()))*(2*x-1)
                out.append(dict(case=c,block=block,position=pos,seed=seed,
                                **dict(zip(COLUMNS,v.tolist()))))
    return out
def create48():
    bind48()
    DATA48.mkdir(exist_ok=True,parents=True)
    import study47
    rows=settings48();seeds={r['seed']for r in rows}
    assert seeds.isdisjoint(r['seed']for r in study40.settings40())
    assert seeds.isdisjoint(r['seed']for r in study47.settings47())
    assert len(rows)==32 and len(seeds)==8
    assert seeds.isdisjoint(r['seed']for r in study33.settings33())
    assert seeds.isdisjoint(r['seed']for r in settings())
    assert sha(OUT/'31_contours.json')=='e0ec28a0013303a65e5f1e4acc52fcf86ed121eaf9bf33acab347de6d2432cfc'
    assert sha(OUT/'23_contours.json')=='63f3ffaae2c6cf5f53c9bf38ecaa69931317b1e41c2e9118db38649152131ae1'
    assert sha(OUT/'27_contours.json')=='dd0b32cb86c58802b41fa78bb66a6c006443395f6038487f82cee9c9ef0fde32'
    assert seeds.isdisjoint(r['seed']for r in settings25())
    assert seeds.isdisjoint(r['seed']for r in settings27())
    assert seeds.isdisjoint(r["seed"] for r in cohort31.settings31())
    jobs=[];inputs=[];tensors=[]
    a,_=base.corners()['S'];ode.lens0('4')
    ode.lens0('5')
    bank=plan13.controls()
    saved=plan13.readj(plan13.T/'selection.json')
    assert saved['S']==23 and saved['R']==104
    assert sha(plan13.T/'pulses.csv')==plan13.readj(plan13.T/'protocol.json')['bank']
    for r in rows:
        for arm,idx,code in [('K',0,'4'),('V',0,'5')]:
            us=50
            with tempfile.TemporaryDirectory(dir=base.W,prefix='xml48_')as folder:
                raw,info=ode.build_xml(a,Path(folder),threshold=400.,code=code,drive=(bank[idx]if idx else None),
                    **{key:r[key]for key in COLUMNS})
            same=shared(raw)
            for b in DESIGNS48:
                blob,changes=alter31(raw,b,r['tensor_fraction'])
                assert shared(blob)==same
                if b=='S15':assert blob==setup24.tensor_change(raw,b,r['tensor_fraction'])[0]
                for q in changes:tensors.append(dict(arm=arm,body=b,case=r['case'],**q))
                x=base.proc(blob,'K')
                stem=f"{arm}_{r['case']}_{b}"
                p=path48(stem)
                if p.exists():assert gzip.decompress(p.read_bytes())==x
                else:
                    p.parent.mkdir(exist_ok=True,parents=True)
                    p.write_bytes(gzip.compress(x,mtime=0))
                prop=base.inspect(x)
                assert abs(prop['muscle_volume']-3.412272089296229)<1.e-8
                inputs.append(dict(stem=stem,hash=dig(x),common=dig(shared(x)),**prop,**audit_initial(x)))
                for law in ('box','disk'):
                    binary=EXE/(law+'_local.exe')
                    jobs.append(dict(arm=arm,case=r['case'],body=b,us=us,law=law,stem=stem,
                                  group='coupled',block=r['block'],position=r['position'],seed=r['seed'],source_sha=dig(x),
                                  binary=binary.relative_to(ROOT).as_posix(),exe_sha=sha(binary),trial=stem+'_'+law))
    assert len(jobs)==256
    jobs.sort(key=lambda j:(j['block'],'VK'.index(j['arm']),j['position'],j['case'],j['law'],j['body']))
    rec=dict(pulses=sha(plan13.T/'pulses.csv'),controllers=sha(plan13.__file__),control_patch=sha(ROOT/'src'/'control_patch.py'),settings=rows,jobs=jobs,script=sha(__file__),generator=sha(source31.__file__),mass_rule=sha(source27.__file__),setup=sha(setup24.__file__),recorder=sha(mt.__file__),
          policy=sha(HERE/'protocols/48_traction.md'),maps=sha(OUT/'31_contours.json'),prior=sha(OUT/'27_contours.json'),source=sha(OUT/'23_contours.json'))
    f=DATA48/'lock.json'
    if f.exists():assert jread(f)==rec
    else:
        assert not (DATA48/'runs').exists()
        djson(f,rec)
    csvout(DATA48/'inputs.csv',inputs);csvout(DATA48/'inertia.csv',tensors);csvout(DATA48/'settings.csv',rows)
    print('Frozen',len(jobs),sha(f),flush=True)
def run48(workers):
    bind48()
    t=time.perf_counter()
    rec=jread(DATA48/'lock.json')
    assert rec['script']==sha(__file__) and rec['recorder']==sha(mt.__file__)
    jobs=rec['jobs'];rows=[];failure=[]
    new=sum(not (DATA48/'runs'/r['trial']/'meta.json').exists()for r in jobs)
    with Meter('48_motion',1.)as meter,ThreadPoolExecutor(max_workers=workers)as pool:
        meter.stage='transfer'
        plan={pool.submit(mt.job33,j,DATA48):j for j in jobs}
        for f in as_completed(plan):
            try:
                r=f.result();rows.append(r)
                if len(rows)%8==0:print(len(rows),'of',len(jobs),r['trial'],r['steps'],round(time.perf_counter()-t,2),flush=True)
                if len(rows)%32==0:csvout(DATA48/'checkpoint.csv',rows)
            except Exception as e:
                failure.append((plan[f]['trial'],str(e)));traceback.print_exc()
    if failure:
        djson(DATA48/'exceptions.json',failure);raise RuntimeError(failure)
    assert len(rows)==len(jobs)
    csvout(DATA48/'runs.csv',sorted(rows,key=lambda r:r['trial']))
    (DATA48/'checkpoint.csv').unlink(missing_ok=True)
    summary=dict(n=len(rows),new=new,workers=workers,elapsed=time.perf_counter()-t,
          steps=sum(int(r['steps'])for r in rows),complete=sum(r['complete']for r in rows),
          two=sum(r['two_seconds']for r in rows),comparable=sum(r['comparable']for r in rows),
          repairs=sum(r['repairs']for r in rows),unresolved=sum(not r['converged']for r in rows))
    djson(DATA48/'summary.json',summary)
    print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=22)
    p.add_argument('--setup',action='store_true');a=p.parse_args()
    if a.setup:create48()
    else:run48(a.jobs)
