"""L16 / identical area and a locally frozen comparison within a new set of load histories."""
from plan12 import *
import recorder16 as execute,measure,collections,argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from monitor import Meter
from design import K
Y=RES/'corridor16c';execute.R=Y;measure.OUT=Y;measure.kk.OUT=Y
PROPOSAL=ROOT/'docs/Corridor16.md'
import corridor_open as sh
PATTERN='APEX_L16'
MASK=IN/'patterns'/(PATTERN+'.json')
CENTRES={'P':.85,'Q':1.}
SEED14=list(range(1616101,1616109))
def settings():
    out=[]
    for i,seed in enumerate(SEED14,1):
        h=qmc.Sobol(7,scramble=True,seed=seed).random_base2(2)
        for j,v in enumerate(h,1):
            for code,mu in CENTRES.items():
                out.append(dict(case=f'{code}{4*(i-1)+j:02d}',block=i,position=j,seed=seed,code=code,centre=mu,
                    **{q:(mu if q=='traction'else C[q])+SCALES[q]*(2*float(x)-1)for q,x in zip(C,v)}))
    assert len(out)==64
    return out
def select():
    Y.mkdir(parents=True,exist_ok=True)
    patterns={};chosen={};records=readtab(Y/'search.csv')
    for k in sh.PARTS[:2]:
        rows=[u for u in records if u['part']==k and float(u['mm_wall'])>=15. and float(u['clearance_mm'])>=12.]
        win=min(rows,key=lambda v:(float(v['worst']),int(v['index'])))
        chosen[k]={key:(value if key in ['part','variant']else float(value))for key,value in win.items()}
        assert float(win['worst'])<.90
        with np.load(Y/'masks.npz')as arr:a=arr['p'+win['index']]
        ref,p=sh.base_mask('S',k)
        assert np.array_equal(sh.binary_fill_holes(a),sh.binary_fill_holes(ref)|(a&~ref))
        exposed=a&~ref
        assert np.all(sh.base(k)[6][exposed]>.012)
        assert sh.label(a)[1]==sh.label(ref)[1]
        assert np.array_equal(np.argwhere(a).sum(0),np.argwhere(ref).sum(0))and a.sum()==ref.sum()
        patterns[k]=dict(mirror=True,pixel_m=.005,rows=[''.join('1'if e else'0'for e in row)for row in a[::-1]])
    data=dict(patterns=patterns)
    if MASK.exists():assert data==readj(MASK)
    else:writej(MASK,data)
    print('Selected L',[(k,x['index'],x['worst'])for k,x in chosen.items()],flush=True)
    writej(Y/'chosen.json',chosen)
def register():
    parent=readj(OUT/'protocol.json');cases=settings()
    if not MASK.is_file():select()
    a,b=corners()['S']
    opts=dict(bitmap_file=PATTERN,bitmap_hash=sha(MASK))
    def op(code):
        file=IN/'patterns'/('APEX_'+code+'15.json')
        return dict(bitmap_file=file.stem,bitmap_hash=sha(file))
    obj=dict(policy=sha(PROPOSAL),design=sha(__file__),solver=sha(Path(execute.__file__)),audit=sha(Path(measure.__file__)),
        samples=sha(Y/'search.csv'),chosen=sha(Y/'chosen.json'),masks=sha(MASK),probes={f.name:sha(f)for f in sorted((RES/'universal15/probes').glob('*.npz'))},designer=sha(Path(sh.__file__)),
        seeds=SEED14,centres=CENTRES,subjects={'S':[a,b],'V':[a,op('V')],'W':[a,op('W')],'L':[a,opts],'D':[a,opts]},cases=cases,source=sha(OUT/'protocol.json'),
        engines=parent['solvers'],planned=dict(main=1024,check=128,fixed=64))
    cf=Y/'protocol.json'
    for t in ('factor12','transfer13','gradient14','decision14','universal15','inset15'):
        assert set(SEED14).isdisjoint(readj(RES/t/'protocol.json')['seeds'])
    if not cf.is_file():
        assert not (Y/'runs').exists()
        writej(cf,obj);checkpoint('L16_lock',sha=sha(cf),n=1216,mask=sha(MASK))
    else:assert obj==readj(cf)
    table(Y/'cases.csv',cases)
    return obj
def generate():
    obj=register();start=time.perf_counter();rows=[];ode.lens0('4')
    chosen=readj(Y/'chosen.json')
    for c in obj['cases']:
        blobs={}
        for b,(a,opt)in obj['subjects'].items():
            if b=='D'and c['position']!=1:continue
            with tempfile.TemporaryDirectory(dir=W,prefix='profile_')as tmp:
                opt={**opt,**{k:c[k]for k in C}}
                if b=='D':opt['tensor_fraction']=0.
                raw,info=ode.build_xml(a,Path(tmp),threshold=400.,**opt)
            blobs[b]=ET.fromstring(raw)
            data=inspect(raw)
            assert abs(data['muscle_volume']-3.412272089296229)<1.e-8
            for side in ('Left','Right'):
                for p,A in zip(sh.PARTS,[.02205,.022625,.01755]):
                    assert abs(data[side+'Mid'+p+'Joint']-A)<1.e-10
            if b!='S':
                expected=readj(RES/('universal15'if b=='V'else'inset15')/'chosen.json')if b in 'VW'else chosen
                assert len(blobs[b].findall('BODY'))==21
                for u,v in zip(blobs['S'].findall('BODY'),blobs[b].findall('BODY')):
                    assert u.get('ID')==v.get('ID')
                    assert all(u.get(k)==v.get(k) for k in u.attrib if k!='MOI'or b=='D')
                for u,v in zip(blobs['S'].findall('MUSCLE'),blobs[b].findall('MUSCLE')):assert u.attrib==v.attrib
                for side in ('Left','Right'):
                    for p in sh.PARTS[:2]:
                        ref,pix=sh.base_mask('S',p,side)
                        j=blobs[b].find(f"JOINT[@ID='{side}Mid{p}Joint']")
                        nx,ny=map(int,j.get('StressBitmapDimensions').split())
                        mask=np.array([x=='1'for x in j.get('StressBitmap')if x in '01']).reshape(ny,nx)[::-1]
                        z=sh.stress(mask,nvec(j.get('StressBitmapPixelSize')),sh.gauges(sh.profile(ref,pix)))
                        assert max(abs(z[i]-expected[p][k])for i,k in enumerate(['expand','centres','solid']))<1e-9
            for arm in ('NK' if b in ('S','L')and c['position']==1 else'N'):
                blob=proc(raw,arm);key=f"{arm}_{c['case']}_{b}";dest=Y/'inputs'/key
                dest.mkdir(parents=True,exist_ok=True)
                (dest/'configuration.xml.gz').write_bytes(gzip.compress(blob,compresslevel=3,mtime=0))
                rows.append(dict(arm=arm,case=c['case'],block=c['block'],offset=c['case'][1:],body=b,key=key,centre=c['centre'],
                   mu=c['traction'],sha256=hashlib.sha256(blob).hexdigest(),tensor_change=info.get('max_segment_tensor_rel',0.),**data))
    assert len(rows)==304
    table(Y/'inputs.csv',rows);checkpoint('L16_inputs',n=len(rows),hash=sha(Y/'inputs.csv'))
    print('L16 prepared',len(rows),'in',time.perf_counter()-start,flush=True)
def jobs():
    obj=register()
    for job in ('paired','dose','outer','half'):
        for r in readtab(Y/'inputs.csv'):
            group='half'if r['arm']=='K'else'outer'if r['case'][0]not in 'PQ'else 'paired'if r['body']in ('S','V','W','L')else'dose'
            if job!=group:continue
            for g,m in itertools.product(LAWS,AXES):
                name=g+'_'+m;key=r['key']
                yield dict(arm=r['arm'],case=r['case'],body=r['body'],us=50 if group=='half'else 100,mode=m,contact=g,
                    src=(Y/'inputs'/key).relative_to(ROOT).as_posix(),source_sha=r['sha256'],binary=(EXE/(name+'.exe')).relative_to(ROOT).as_posix(),
                    exe_sha=obj['engines'][name],trial=key+'_'+name)
def run(threads):
    plan=list(jobs());rows=[];t=time.perf_counter()
    assert len(plan)==len(set(r['trial']for r in plan))==1216
    for n,u in readj(Y/'protocol.json')['engines'].items():assert sha(EXE/(n+'.exe'))==u
    assert shutil.disk_usage(str(Y)).free>8*1024**3
    with Meter('corridor16c',2.)as meter,ThreadPoolExecutor(threads)as pool:
        for job in as_completed([pool.submit(execute.solve,r)for r in plan]):
            rows.append(job.result());n=len(rows)
            meter.stage='new'if n<=1088 else 'half'
            if n%64==0 or n in (1,16,48):
                stats=dict(n=n,steps=sum(int(r['steps'])for r in rows),elapsed=round(time.perf_counter()-t,2))
                print('L16',stats,flush=True)
                if n%512==0:
                    table(Y/'runs.csv',sorted(rows,key=lambda z:z['trial']));checkpoint('corridor16c_batch',**stats)
    table(Y/'runs.csv',sorted(rows,key=lambda z:z['trial']))
    q=dict(n=len(rows),steps=sum(int(r['steps'])for r in rows),elapsed_s=time.perf_counter()-t,workers=threads,
       complete=sum(r['complete']for r in rows),repairs=sum(r['repairs']for r in rows),nonconv=sum(r['nonconv']for r in rows))
    writej(Y/'run_summary.json',q);checkpoint('corridor16c_solver',**q);print(q)
def reduce_all(threads):
    t=time.perf_counter()
    instances=readtab(Y/'inputs.csv')
    with Meter('corridor16c_review',1.)as meter,ThreadPoolExecutor(threads)as pool:
        meter.stage='verification'
        d=list(pool.map(measure.control,[r['key']for r in instances]))
    # L16 uses four, rather than eight, paired offsets per scramble.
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
    assert status['trials']==1216 and status['steps']==readj(Y/'run_summary.json')['steps']
    writej(rv/'summary.json',status);checkpoint('corridor16c_review',**status);print(status,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=29);p.add_argument('stage',choices=['generate','run','audit','all'])
    a=p.parse_args()
    if a.stage in ('generate','all'):generate()
    if a.stage in ('run','all'):run(a.threads)
    if a.stage in ('audit','all'):reduce_all(min(5,a.threads))
