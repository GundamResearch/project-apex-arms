"""Round-trip check for the three distribution folders and the reusable body set."""
from io_apex import *
from pathlib import PurePosixPath
import io,zipfile,sys,re,subprocess,time,hashlib
REPORT=OUT/'release/qa'
LOCAL=Path(os.environ['APEX_WORK'])/'tmp'
LIBOUT=Path(os.environ['APEX_LIB'])/'outputs'
def extract(prefix):
    assert re.fullmatch('[a-z0-9_-]{1,15}',prefix)
    d=LOCAL/('移动验收 '+prefix)
    assert d.resolve().parent==LOCAL.resolve()
    d.mkdir(exist_ok=False)
    data={}
    for stem in ('APEX_Review','APEX_Arms','APEX_Press','APEX_Portraits'):
        meta=get(REPORT/(stem+'.json'))
        f=(LIBOUT if stem in ('APEX_Review','APEX_Portraits') else ROOT/'release')/meta['file']
        assert meta['sha256']==sha(f)
        with zipfile.ZipFile(f) as z:
            fns=z.namelist()
            assert len(fns)==len(set(fns))==len({k.lower() for k in fns})==meta['files']
            assert all('..' not in PurePosixPath(k).parts and (d/k).resolve().is_relative_to(d) and not ':' in k and not '\\' in k and k.startswith(meta['folder']+'/') for k in fns)
            z.extractall(d)
        folder=d/meta['folder']
        rows=readcsv(folder/'MANIFEST.csv')
        assert len(rows)==meta['files']-1
        assert {y['path'] for y in rows}|{'MANIFEST.csv'}=={s.relative_to(folder).as_posix() for s in folder.rglob('*') if s.is_file()}
        for row in rows:
            p=folder/row['path']
            assert p.stat().st_size==int(row['bytes']) and sha(p)==row['sha256'],p
        assert sha(folder/'MANIFEST.csv')==meta['manifest_sha256']
        data[stem]=dict(bytes=f.stat().st_size,checked=len(rows),sha256=meta['sha256'])
        print(stem,meta['files'],meta['sha256'],flush=True)
    put(REPORT/('roundtrip_'+prefix+'.json'),data)
    return d
def lab(d):
    import lab_audit
    lab_audit.OUT=REPORT
    f=d/'APEX Review/lab/index.html'
    for k in ['entry','software','viewport']:
        lab_audit.run(f,k,'relocated_'+k)
def run():
    key=sys.argv[1]
    d=extract(key)
    for folder,command in [('APEX Arms','check_arms.py'),('APEX Review','verify.py --files'),('APEX Review','check_arms.py'),('APEX Review','verify.py --standard --jobs 3')]:
        print(folder,command,flush=True)
        subprocess.run([sys.executable,'-I','-B','-X','utf8']+command.split(),check=True,cwd=d/folder)
    if 'lab' in sys.argv:lab(d)
if __name__=='__main__':run()
