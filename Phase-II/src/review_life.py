"""Verify the accompanying life-table archive. The quick path uses only the standard library."""
import argparse, csv, decimal, os, sys, subprocess, hashlib, shutil, time, json, datetime
from pathlib import Path
from collections import Counter
import check_stationary as audit,capped,check_floor
base=Path(__file__).resolve().parents[1]
def sig(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(2**19),b''):h.update(buf)
    return h.hexdigest()
def check_source():
    manifest=base/'CHECKSUMS.tsv'
    if manifest.exists() and (base/'01_Replacement.pdf').exists():
        files=0
        for line in manifest.read_text(encoding='utf-8').splitlines():
            value,name=line.split('\t')
            assert sig(base/name)==value,name
            files+=1
        print('Archive contents verified',files)
    with (base/'data/life/sources.csv').open(encoding='utf-8-sig',newline='') as f:
        for item in csv.DictReader(f):
            assert sig(base/'data/life'/item['file'])==item['sha256']
def quick():
    with decimal.localcontext() as d:
        d.prec=50
        records=audit.read(base/'results/life/extracted.csv')
        gtr=[x for x in records if x['model']=='GTR']
        a=Counter(k for r in gtr for k,v in audit.direct(r).items() if v)
        print('Primary rows',len(gtr),'Floor fails',a['floor'],'Age flags',a['outside'],'Quiet failures',a['quiet'])
        assert len(gtr)==32 and (a['floor'],a['outside'],a['quiet'])==(13,10,4)
        roots=[audit.root_bounds(v) for v in gtr]
        assert sum(v[3] is not None for v in roots)==19
        print('Example 02 min R, raw first moment', *(str(x.quantize(decimal.Decimal('0.000001'))) for x in (roots[0][0],roots[0][2])))
        active=capped.rows(records)
        old=[q['id'] for q in active if not q['delay'] and q['too_young']]
        new=[q['id'] for q in active if q['delay'] and q['too_young']]
        print('Below age limits, cap only',old,'with no births in first year',new)
        assert old==['T3-23','T3-32'] and new==['T3-14','T3-23','T3-32']
        row17={(v['type'],v['form']):v['shape'] for v in gtr if v['sm']=='17'}
        hits=Counter(k for v in gtr for k,z in audit.shifted(v,row17).items() if abs(z-decimal.Decimal(v[k]))<=audit.HALF)
        assert dict(hits)=={'e0':32,'ead':32,'value':28}
        print('Alternative formula matches, exploratory',dict(hits))
        frac=check_floor.proof()[1]
        print('Minimum guaranteed proportion under stated assumptions',f'{frac:.9f}')
        assert abs(frac-.518981146444)<1e-10
def work(run_r,monte,device,jobs):
    path=base/'recheck'/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S-%fZ')
    path.mkdir(exist_ok=False,parents=True)
    (path/'tmp').mkdir()
    e=os.environ.copy()
    e.update(APEX_OUTPUT=str(path),APEX_JOBS=str(jobs),APEX_LIFE_CPU='1' if not device else '0',
      OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
      TMPDIR=str(path/'tmp'),TEMP=str(path/'tmp'),TMP=str(path/'tmp'),PYTHONUTF8='1',PYTHONIOENCODING='utf-8',
      PYTHONDONTWRITEBYTECODE='1',APEX_PAIR_DIR=str(path/'life/paired'))
    t=time.monotonic()
    def run(name,args=None):
        cmd=args or [sys.executable,'-B',str(base/'src'/(name+'.py'))]
        print('Running',name,flush=True)
        proc=subprocess.run(cmd,cwd=base,env=e,capture_output=True)
        (path/(name+'.log')).write_bytes(proc.stdout+b'\n'+proc.stderr)
        if proc.returncode:
            print(proc.stderr.decode('utf-8',errors='replace')[-1500:])
            raise RuntimeError(str(path/(name+'.log')))
    run('feasibility')
    if run_r:
        run('sad_replay',['Rscript','--vanilla','-e',"""script<-readLines('data/life/SAD_survivorship_curves_extant_species_dinosaurs.R',encoding='latin1',warn=FALSE);inputs<-read.csv(file.path(Sys.getenv('APEX_OUTPUT'),'life','extracted.csv'));target<-file.path(Sys.getenv('APEX_OUTPUT'),'life','legacy_R.csv');source('src/sad_replay.R')"""])
    else:
        shutil.copyfile(base/'results/life/legacy_R.csv',path/'life/legacy_R.csv')
        print('Using archived 2021 R replay, not rerunning R')
    for name in ['life_bounds','life_precise','conditional_bounds','offsets','cap_check','mixture_transport','forced_age','mixture_median']:run(name)
    run('near_limit',[sys.executable,'-B',str(base/'src/near_limit.py')]+(['--cuda'] if device else []))
    if monte:
        if device:run('life_sim')
        run('life_cpu',[sys.executable,'-B',str(base/'src/life_cpu.py')]+(['--cuda'] if device else []))
    for name,fields in [('summary',['age_out','impossible','impossible_within','LP_age_finite','LP_mass_finite']),
                        ('adult',['GTR','GTR_2','pypdf_cells']),('conventions',['GTR','incomplete_V']),
                        ('cap',['enumeration']),('forced/checks',['exact_checks','guaranteed'])]:
        old,new=[json.loads((h/'life'/(name+'.json')).read_text(encoding='utf-8')) for h in (base/'results',path)]
        for f in fields:
            if type(old[f])==float:assert abs(new[f]-old[f])<1e-10
            else:assert new[f]==old[f]
    for name,fields in [('controls',['recomputed_R','unscaled_moment','root','stable_time']),
                        ('monotone',['g_min','g_max','m_min','m_max']),('forced/risk',['lo','hi','independent']),
                        ('dependence/risk',['lo','hi','independent']),('mixture/quantile',['median','lo','hi'])]:
        a,b=[list(csv.DictReader((h/'life'/(name+'.csv')).read_text(encoding='utf-8').splitlines())) for h in (base/'results',path)]
        assert len(a)==len(b)
        for x,y in zip(a,b):
            for k in fields:
                if x[k]=='':assert y[k]==''
                else:assert abs(float(x[k])-float(y[k]))<2.e-8*max(1.,abs(float(x[k]))),(name,k,x[k],y[k])
    print('Passed expanded checks in %.2f seconds. New log and outputs in'% (time.monotonic()-t),path)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O. These tests depend on assertions.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expanded',action='store_true',help='Rebuild the analytical tables, LP and probability bounds with CPU dependencies')
    parser.add_argument('--r',action='store_true',help='Run the native R wrapper instead of reusing the recorded results')
    parser.add_argument('--monte',action='store_true',help='Include all 84 million CPU evaluations')
    parser.add_argument('--cuda',action='store_true',help='Also reproduce the 119 CUDA jobs and compare all rows')
    parser.add_argument('--jobs',type=int,default=1)
    x=parser.parse_args()
    check_source();quick()
    if any([x.expanded,x.r,x.monte,x.cuda]):work(x.r,x.monte or x.cuda,x.cuda,x.jobs)
    print('PASS')
