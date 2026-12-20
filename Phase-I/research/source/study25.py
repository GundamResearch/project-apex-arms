"""New locked independent movements of S15, C, T25, R25.
Study 24's recorder and inertia routine are shared. Bind only this execution's
map lookup and scenario directory. No data in the 24 test are modified.
"""
from motion24 import *
from freeze25 import fixed25
import setup24,motion24
import re
DATA25=OUT/'live25'
DESIGNS=('S15','C','T25','R25')
def path25(s):return DATA25/'inputs'/s/'configuration.xml.gz'
def bind25():
    setup24.fixed=fixed25
    motion24.path24=path25
def settings25():
    out=[]
    for block in range(1,9):
        seed=2507100+block
        for pos,x in enumerate(qmc.Sobol(len(COLUMNS),scramble=True,seed=seed).random_base2(1),1):
            for name,mu in [('P',.85),('Q',1.)]:
                c=f'{name}{2*(block-1)+pos:02d}'
                r=CENTER.copy();r[0]=mu
                v=r+np.array(list(base.SCALES.values()))*(2*x-1)
                out.append(dict(case=c,block=block,position=pos,seed=seed,extra=int(pos==1 and name==('P'if block%2 else'Q')),
                                **dict(zip(COLUMNS,v.tolist()))))
    return out
def create25():
    bind25()
    DATA25.mkdir(exist_ok=True,parents=True)
    rows=settings25();seeds={r['seed']for r in rows}
    assert len(rows)==32 and len(seeds)==8 and sum(r['extra']for r in rows)==8
    assert seeds.isdisjoint(r['seed']for r in settings())
    assert sha(OUT/'25_contours.json')=='e024062bf55b4391977368f4e609758232502b8ad0e9ec08d1afb22fd27b49da'
    assert sha(OUT/'23_contours.json')=='63f3ffaae2c6cf5f53c9bf38ecaa69931317b1e41c2e9118db38649152131ae1'
    jobs=[];inputs=[];tensors=[]
    a,_=base.corners()['S'];ode.lens0('4')
    for r in rows:
        with tempfile.TemporaryDirectory(dir=base.W,prefix='xml25_')as folder:
            raw,info=ode.build_xml(a,Path(folder),threshold=400.,**{key:r[key]for key in COLUMNS})
        same=without_tensor(raw)
        for b in DESIGNS:
            blob,changes=setup24.tensor_change(raw,b,r['tensor_fraction'])
            assert without_tensor(blob)==same
            for q in changes:tensors.append(dict(body=b,case=r['case'],**q))
            for us in (50,25)if r['extra']else(50,):
                arm='K' if us==50 else 'U'
                x=base.proc(blob,'K')
                if us==25:
                    x,n=re.subn(rb' IntegrationStepSize="[^"]+"',f' IntegrationStepSize="{us/1.e6:.17g}"'.encode(),x)
                    assert n==1
                stem=f"{arm}_{r['case']}_{b}"
                p=path25(stem)
                if p.exists():assert gzip.decompress(p.read_bytes())==x
                else:
                    p.parent.mkdir(exist_ok=True,parents=True)
                    p.write_bytes(gzip.compress(x,mtime=0))
                prop=base.inspect(x)
                assert abs(prop['muscle_volume']-3.412272089296229)<1.e-8
                inputs.append(dict(stem=stem,hash=dig(x),common=dig(without_tensor(x)),**prop))
                for law in ('box','disk'):
                    binary=EXE/(law+'_local.exe')
                    jobs.append(dict(arm=arm,case=r['case'],body=b,us=us,law=law,stem=stem,
                                  group='absolute',block=r['block'],position=r['position'],seed=r['seed'],source_sha=dig(x),
                                  binary=binary.relative_to(ROOT).as_posix(),exe_sha=sha(binary),trial=stem+'_'+law))
    assert len(jobs)==320
    jobs.sort(key=lambda j:(j['us']==25,j['block'],j['position'],j['case'],j['law'],j['body']))
    rec=dict(settings=rows,jobs=jobs,script=sha(__file__),setup=sha(setup24.__file__),recorder=sha(motion24.__file__),
          policy=sha(HERE/'protocols/25b_holdout.md'),maps=sha(OUT/'25_contours.json'),source=sha(OUT/'23_contours.json'))
    f=DATA25/'lock.json'
    if f.exists():assert jread(f)==rec
    else:
        assert not (DATA25/'runs').exists()
        djson(f,rec)
    csvout(DATA25/'inputs.csv',inputs);csvout(DATA25/'inertia.csv',tensors);csvout(DATA25/'settings.csv',rows)
    print('Frozen',len(jobs),sha(f),flush=True)
def run25b(workers):
    bind25()
    t=time.perf_counter()
    rec=jread(DATA25/'lock.json')
    assert rec['script']==sha(__file__) and rec['recorder']==sha(motion24.__file__)
    jobs=rec['jobs'];rows=[];failure=[]
    new=sum(not (DATA25/'runs'/r['trial']/'meta.json').exists()for r in jobs)
    with Meter('25b_motion',1.)as meter,ThreadPoolExecutor(max_workers=workers)as pool:
        meter.stage='clearance_heldout'
        plan={pool.submit(job24,j,DATA25):j for j in jobs}
        for f in as_completed(plan):
            try:
                r=f.result();rows.append(r)
                if len(rows)%8==0:print(len(rows),'of',len(jobs),r['trial'],r['steps'],round(time.perf_counter()-t,2),flush=True)
                if len(rows)%32==0:csvout(DATA25/'checkpoint.csv',rows)
            except Exception as e:
                failure.append((plan[f]['trial'],str(e)));traceback.print_exc()
    if failure:
        djson(DATA25/'exceptions.json',failure);raise RuntimeError(failure)
    assert len(rows)==len(jobs)
    csvout(DATA25/'runs.csv',sorted(rows,key=lambda r:r['trial']))
    (DATA25/'checkpoint.csv').unlink(missing_ok=True)
    summary=dict(n=len(rows),new=new,workers=workers,elapsed=time.perf_counter()-t,
          steps=sum(int(r['steps'])for r in rows),complete=sum(r['complete']for r in rows),
          two=sum(r['two_seconds']for r in rows),comparable=sum(r['comparable']for r in rows),
          repairs=sum(r['repairs']for r in rows),unresolved=sum(not r['converged']for r in rows))
    djson(DATA25/'summary.json',summary)
    print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=22)
    p.add_argument('--setup',action='store_true');a=p.parse_args()
    if a.setup:create25()
    else:run25b(a.jobs)
