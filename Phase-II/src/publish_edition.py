"""Offline review edition. Content keyed by SHA-256. Only explicit asset groups are distributed."""
from deliver_kit import *
from package_lab import gather_lab
import csv,io,sys,re,json,stat,hashlib,time
from pathlib import Path
E=ROOT/'release'
QA=OUT/'release/qa'
LIBOUT=LIB/'outputs'
R=OUT/'release'
CH='启动 PROJECT APEX.html'
def safe(p):
    if p.is_symlink() or p.lstat().st_file_attributes&stat.FILE_ATTRIBUTE_REPARSE_POINT:raise ValueError(p)
    if not any(p.resolve().is_relative_to(d) for d in (ROOT,LIB)):raise ValueError(p)
def add(r,k,f):
    assert k not in r or r[k]==f,k
    if isinstance(f,Path):
        safe(f);assert f.is_file(),f
    r[k]=f
def files(r,path,patterns,where='',base=ROOT):
    folder=base/path
    safe(folder)
    for pat in patterns.split():
        for f in sorted(folder.glob(pat)):
            if not f.is_file() or f.name.startswith(('.','~')) or f.suffix in {'.pyc','.partial','.bak'}:continue
            if '__pycache__' in f.parts:continue
            add(r,where+f.relative_to(base).as_posix(),f)
def include(r,*names):
    for name in names:add(r,name,ROOT/name)
def quick(r):
    include(r,'check_arms.py','docs/Arm_check.md','results/release/directions/traits.json','results/release/directions/dual.json')
    files(r,'results/release/arm_audit','*')
def human():
    r={}
    include(r,'index.html',CH,'README.md','核对核心结果.cmd','硬件性能报告.md','verify.py')
    files(r,'.','requirements*.txt')
    files(r,'reproduction','*.zip replays.json')
    files(r,'guide','*.css *.js *.html')
    r['guide/paths.js']=b'window.APEX_SHELF={lib:"models/",local:false};\n'
    r['验收说明.html']='<html lang="zh-CN"><head><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=guide/验收说明.html"><title>PROJECT APEX</title></head><body><a href="guide/验收说明.html">查看验收说明</a></body></html>'.encode('utf8')
    r['验收说明.md']=(ROOT/'docs/Release_CN.md').read_text(encoding='utf8').replace('](../','](').encode('utf8')
    files(r,'output/pdf','*.pdf')
    files(r,'docs','*.md *.txt')
    files(r,'media','**/*.png **/*.pdf **/*.csv *.md *.mp4 *.txt *.srt')
    files(r,'paper','typeset.css *.md qa/*.json kit/*')
    files(r,'data','*.csv literature/*.csv literature/*.json literature/metadata/*.json screen/*.csv */*.md */sources.csv */*/sources.csv links/wilson_sources.csv')
    include(r,'data/traits/bone_parts.csv','data/raw/peerj-05-3420-s004.xml','data/raw/peerj-07-6432-s003.xlsx',
        'data/raw/41598_2017_2161_MOESM1_ESM.xls','data/raw/Gignac-S1.csv','data/raw/Gignac-S2-teeth.csv','data/raw/Snively-S3.csv',
        'data/raw/reference_body.json','data/traits/Gignac-S2-pressure.csv','data/traits/tissues.csv','data/traits/limb_input.json')
    quick(r)
    for folder in ('synthesis','directions','portraits','film','reference','head','kit_tests'):
        files(r,'results/release/'+folder,'*.csv *.json *.gz')
    files(r,'results/release','*.csv *.json *.gz')
    files(r,'results/release/qa','closed_digest.log repeat_unit.txt minimal.json relocated_entry.json relocated_software.json relocated_viewport.json pairs_local.json')
    for a in readcsv(R/'simulation_counts.csv'):
        assert sha(ROOT/a['input'])==a['sha256']
        include(r,a['input'])
    files(r,'results/earth','*.csv')
    files(r,'results/supported_years','*.csv')
    files(r,'results/performance','*.json *.csv')
    files(r,'results/bridge','device*')
    files(r,'results/reader','portable*.json functional.json responsive.json fallback.json')
    files(r,'results/ecosystem','*.csv validation/*.csv validation/benchmark.json validation/precision.json worlds/**/plan.json worlds/tracking/*_gpu/verification.json')
    files(r,'results/ecosystem/worlds/branches','p*.json gpu_*.csv run_*.json')
    files(r,'results/object/allocation/axis_choice/experience/dense/availability/angle320/equal','*.csv all_sets.json replay.json exact.json')
    for path in ('src','tests'):
        files(r,path,'**/*.py **/*.md **/*.txt **/*.R **/*.c **/*.cu **/*.h **/*.cjs **/*.js **/*.json')
    files(r,'protocol','*.md *.json')
    for k,v in gather_lab().items():
        add(r,'lab/'+k,v)
    for folder in ('Atlas','Portraits'):
        files(r,folder,'*.blend *.glb *.js *.json *.py *.md *.png','models/',LIB)
    add(r,'models/LICENSE.md',LIB/'LICENSE.md')
    for name in ('APEX Load.zip','APEX Referee.zip'):
        add(r,'models/outputs/'+name,LIBOUT/name)
    photos=sorted({n for n in re.findall(r"""['"](\d\d [A-Z][A-Za-z ]+)['"]""",(ROOT/'guide/site.js').read_text(encoding='utf8')) if (LIB/'Plates'/(n+'.png')).exists()})
    assert len(photos)>=8,photos
    for n in photos:
        add(r,'models/Plates/'+n+'.png',LIB/'Plates'/(n+'.png'))
    return r
def bodylib():
    r={}
    for folder in ('Atlas','Portraits'):
        files(r,folder,'*.blend *.glb *.js *.json *.py *.md *.png','',LIB)
    add(r,'LICENSE.md',LIB/'LICENSE.md')
    for f in ('anatomy.py','portrait_records.py','atlas_bodies.py','model_notes.py'):
        add(r,'Source/'+f,ROOT/'src'/f)
    return r
def focused():
    r={}
    quick(r)
    files(r,'guide','pairs*.js pairs.html pairs.css')
    r['guide/paths.js']=b'/* Standalone research note. */\n'
    include(r,'reproduction/00F_Directions.zip','docs/Read_the_directions.md','media/CREDITS.md','media/Contact.png','media/Arms.png','media/Outcomes.png',
        'output/pdf/00_AfterTheBoundary.pdf','output/pdf/00_Directions_EN.pdf','protocol/71_branches.md','data/sources.csv','data/traits.csv',
        'src/units_independent.py','src/extract_arm_check.py')
    for f in ['05_ArmContact.pdf']:
        if (ROOT/'output/pdf'/f).is_file():include(r,'output/pdf/'+f)
    if (ROOT/'media/figures/05_ArmContact').is_dir():files(r,'media/figures/05_ArmContact','*.pdf *.png *.csv')
    if (ROOT/'docs/Focus.txt').is_file():add(r,'README.txt',ROOT/'docs/Focus.txt')
    files(r,'media/figures/00_AfterTheBoundary','Length* Atlas1.* Atlas4.*')
    files(r,'results/release/directions','*.csv *.json')
    return r
def media():
    r={}
    files(r,'media','*.mp4 *.srt *.png *.csv *.md *.txt')
    include(r,'docs/Social.md','docs/Editorial.md','output/pdf/00_Directions_EN.pdf','output/pdf/00_Directions_CN.pdf')
    if (ROOT/'output/pdf/05_ArmContact.pdf').is_file():include(r,'output/pdf/05_ArmContact.pdf','media/figures/05_ArmContact/Arm2.pdf','media/figures/05_ArmContact/Arm2.png','media/figures/05_ArmContact/captions.csv')
    if (ROOT/'docs/Press.txt').is_file():add(r,'README.txt',ROOT/'docs/Press.txt')
    return r
def raw(v):return v if isinstance(v,bytes) else v.read_bytes()
def inspect(r):
    flags=[];t0=time.monotonic()
    for name,v in r.items():
        data=raw(v)
        if name.lower().endswith(('.txt','.js','.css','.log','.py','.h','.csv','.json','.md','.html','.cmd')):
            if re.search(rb'[A-Z]:[/\\]+Users[/\\]+|\bfile:///[a-zA-Z]:|(?:-----BEGIN [A-Z]* ?PRIVATE KEY-----)',data,re.I) or any(x.encode('utf8') in data for x in ['给陈'+'老师','GPT'+'缓存','Open'+'Code\\Data']):flags.append(name)
        if len(name)>204:flags.append((name,len(name)))
    print('inspection',len(r),round(time.monotonic()-t0,1),flags[:20],flush=True)
    assert not flags,flags
    assert not any(k.endswith(('.dll','.exe','.pyd','.pyc')) for k in r)
def edition(name,r,place):
    start=time.perf_counter()
    inspect(r)
    s=io.StringIO()
    writer=csv.writer(s,lineterminator='\n')
    writer.writerow(('path','bytes','sha256'))
    total=0
    for k,x in sorted(r.items()):
        b=raw(x);total+=len(b);writer.writerow((k,len(b),hashlib.sha256(b).hexdigest()))
    r['MANIFEST.csv']=s.getvalue().encode('utf8')
    folder=name.replace('APEX_','APEX ')
    target=pack(name,{folder+'/'+k:v for k,v in r.items()},place)
    info=dict(file=target.name,folder=folder,files=len(r),listed_bytes=total,bytes=target.stat().st_size,sha256=sha(target),
       max_path=max(len(q) for q in r),manifest_sha256=hashlib.sha256(r['MANIFEST.csv']).hexdigest(),wall_s=round(time.perf_counter()-start,3))
    put(QA/(name+'.json'),info);print(info,flush=True)
    return target
def review():return edition('APEX_Review',human(),LIBOUT)
def build():
    todo=sys.argv[1:] or ['models','focus','media','review']
    if 'models' in todo:edition('APEX_Portraits',bodylib(),LIBOUT)
    if 'focus' in todo:edition('APEX_Arms',focused(),E)
    if 'media' in todo:edition('APEX_Press',media(),E)
    if 'check' in todo:
        r=human();print('bytes',sum(len(raw(x)) for x in r.values()))
        inspect(r)
    if 'review' in todo:review()
if __name__=='__main__':build()
