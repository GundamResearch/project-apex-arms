"""Deterministic research archives. Re-extract, checksum and run away from project paths."""
from io_apex import *
from hashlib import sha256
import os,tempfile,subprocess,sys,shutil,zipfile
from time import perf_counter
from pathlib import PurePosixPath
LIB=Path(os.environ.get('APEX_LIB',''))
WORK=Path(os.getenv('APEX_WORK',ROOT))/'tmp'
OUTBOX=ROOT/'reproduction'
F=OUT/'release'
TEST=OUT/'release/kit_tests'
def pack(name,items,directory=OUTBOX):
    assert name.replace('_','').isalnum()
    directory.mkdir(exist_ok=True,parents=True)
    target=directory/(name+'.zip')
    tmp=target.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        seen=set()
        for k,v in sorted(items.items()):
            path=PurePosixPath(k)
            assert k.casefold() not in seen and '..' not in path.parts and not path.is_absolute() and '\\' not in k and ':' not in k
            seen.add(k.casefold())
            blob=v if isinstance(v,bytes) else Path(v).read_bytes()
            info=zipfile.ZipInfo(k,date_time=(2026,12,20,0,0,0))
            info.compress_type=zipfile.ZIP_STORED if k.lower().endswith(('.gz','.z','.zip','.npz','.mp4','.webp','.png')) else zipfile.ZIP_DEFLATED
            info.external_attr=0o644<<16
            z.writestr(info,blob)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert set(z.namelist())==set(items)
    tmp.replace(target)
    return target
def run_archive(name,items,func,args=(),mutation=None,isolated=True):
    import csv,io
    assert func in items and 'MANIFEST.csv' not in items
    man=io.StringIO();c=csv.writer(man,lineterminator='\n')
    c.writerow(['path','sha256'])
    for k,v in sorted(items.items()):
        c.writerow([k,sha256(v).hexdigest() if isinstance(v,bytes) else sha(v)])
    items['MANIFEST.csv']=man.getvalue().encode('utf-8')
    f=pack(name,items)
    with tempfile.TemporaryDirectory(dir=WORK,prefix='复现 APEX 移动 ') as h:
        root=Path(h)
        with zipfile.ZipFile(f) as z:z.extractall(root)
        for row in readcsv(root/'MANIFEST.csv'):assert sha(root/row['path'])==row['sha256']
        cmd=[sys.executable]+(['-I'] if isolated else [])+[func]+list(args)
        env=dict(os.environ)
        for v in list(env):
            if v.startswith('APEX_'):env.pop(v)
        if isolated:env.pop('PYTHONPATH',None)
        else:env['PYTHONPATH']=os.pathsep.join(k for k in env.get('PYTHONPATH','').split(os.pathsep) if Path(k).resolve()!=(ROOT/'src').resolve())
        start=perf_counter()
        r=subprocess.run(cmd,cwd=root,env=env,capture_output=True)
        if r.returncode:raise RuntimeError(r.stderr.decode(errors='replace')[-2500:])
        out=r.stdout.decode('utf8',errors='replace');print(out[-280:],flush=True)
        info=dict(file=f.name,bytes=f.stat().st_size,sha=sha(f),files=len(items),duration=perf_counter()-start,
             input=func,arguments=args,isolated=isolated,output=out)
        if mutation:
            with (root/mutation).open('ab') as fp:fp.write(b'1')
            r=subprocess.run(cmd,cwd=root,env=env,capture_output=True)
            assert r.returncode!=0 and b'AssertionError' in r.stderr
            info.update(mutation=mutation,rejected=True)
        put(TEST/(name+'.json'),info)
        print(f.name,info['sha'],info['bytes'],round(info['duration'],3))
    return info
def observations():
    src=F/'observations'
    items={'observations/'+a.name:a for a in src.iterdir() if a.is_file()}
    items.update({'README.md':ROOT/'docs/Read_the_data.md','replay_evidence.py':ROOT/'src/replay_evidence.py'})
    return run_archive('00A_EndpointAudit',items,'replay_evidence.py',mutation='observations/CC_main.csv.gz')
def world():
    src=F/'world'
    items={a.name:a for a in src.iterdir() if a.is_file() and a.name!='checksums.csv'}
    items.update({'README.md':ROOT/'docs/Run_the_world.md','run_world.py':ROOT/'src/run_world.py',
        'SOURCES/sources.csv':INPUT/'sources.csv','SOURCES/traits.csv':INPUT/'traits.csv','SOURCES/references.json':INPUT/'literature/references.json'})
    items['observed_individuals.py']=ROOT/'src/observed_individuals.py'
    for k in ['traits.json','adults.csv.gz','examples.csv','profiles.csv','checks.json']:items['profiles/'+k]=F/'portraits'/k
    dump(src/'checksums.csv',[dict(path=k,sha256=sha(v)) for k,v in sorted(items.items())])
    items['checksums.csv']=src/'checksums.csv'
    profile=run_archive('00B_RerunWorlds',dict(items),'observed_individuals.py',mutation='profiles/examples.csv',isolated=False)
    put(TEST/'00B_Portraits.json',profile)
    res=run_archive('00B_RerunWorlds',items,'run_world.py',mutation='grid.z',isolated=False)
    assert profile['sha']==res['sha']
    return res
def contact():
    src=F/'contact'
    items={'contact/'+a.name:a for a in src.iterdir() if a.is_file()}
    items.update({'README.md':ROOT/'docs/Read_the_contact.md','replay_evidence.py':ROOT/'src/replay_evidence.py','replay_contact.py':ROOT/'src/replay_contact.py'})
    return run_archive('00C_ContactSensitivity',items,'replay_contact.py',mutation='contact/response.csv.gz')
def body_reference():
    items={s:ROOT/s for s in ('data/raw/peerj-05-3420-s004.xml','data/raw/peerj-07-6432-s003.xlsx','data/raw/reference_body.json','data/traits/bone_parts.csv')}
    items.update({'reference/'+a.name:a for a in (F/'reference').iterdir() if a.is_file()})
    items.update({'README.md':ROOT/'docs/Check_the_reference.md','reference_replay.py':ROOT/'src/reference_replay.py'})
    return run_archive('00D_BodyReference',items,'reference_replay.py',mutation='data/raw/reference_body.json')
def pursuit():
    src=F/'pursuit'
    items={'pursuit/'+a.name:a for a in src.iterdir() if a.is_file()}
    items['README.md']=ROOT/'docs/Read_the_pursuit.md'
    for name in ('replay_evidence.py','replay_pursuit.py','arcs_check.py'):items[name]=ROOT/'src'/name
    return run_archive('00E_Pursuit',items,'replay_pursuit.py',mutation='pursuit/choices.json.gz')
def choice():
    src=F/'choice'
    items={'choice/'+a.name:a for a in src.iterdir() if a.is_file()}
    items['README.md']=ROOT/'docs/Read_the_choice.md'
    for name in ('replay_choice.py','both_bits.py','check_arm_loads.py','check_joint.c','cue_check.py'):
        items[name]=ROOT/'src'/name
    for f in (ROOT/'protocol').glob('107*.md'):items['protocol/'+f.name]=f
    first=run_archive('04_OneBit',dict(items),'check_arm_loads.py',mutation='choice/moments.json')
    put(TEST/'04A_LoadCheck.json',first)
    second=run_archive('04_OneBit',items,'replay_choice.py',mutation='choice/flags.bin.gz')
    assert second['sha']==first['sha']
    return second
if __name__=='__main__':
    observations();world();contact();body_reference();pursuit();choice()
