"""Package the sectional atlas separately from the research files."""
from io_apex import *
import tempfile,zipfile,subprocess
LIB=Path(os.environ['APEX_LIB'])
def make():
    with (LIB/'Source/one_moment.py').open(encoding='utf8') as f:assert 'CC BY 4.0 PROJECT APEX' not in f.read()
    assert sha(LIB/'Source/profiles.csv')==sha(OUT/'cranial/profiles.csv')
    files=['One moment.md','One moment.blend','One moment.glb','Source/one_moment.py','Source/profiles.csv']
    for typ in ('blend','glb'):
        proof='Validation/sections.'+typ+'.json';q=get(LIB/proof);files.append(proof)
        assert q['sha256']==sha(LIB/('One moment.'+typ)) and q['max_relative']<1.e-6
    for i in range(32,37):
        a,=list((LIB/'Plates').glob(str(i)+' *.png'))
        assert a.stat().st_size>100000
        files.append(a.relative_to(LIB).as_posix())
    z=LIB/'outputs/APEX Sections.zip'
    with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as h:
        for k in files:h.write(LIB/k,k)
    print(z,z.stat().st_size,sha(z))
    with tempfile.TemporaryDirectory(prefix='sections ') as t:
        d=Path(t)
        with zipfile.ZipFile(z) as h:
            assert h.testzip() is None
            h.extractall(d)
        assert all(sha(LIB/k)==sha(d/k) for k in files)
        if len(sys.argv)>2:
            for q in ['check','glb','files']:
                commands=[sys.argv[1],'--background','--factory-startup','--disable-autoexec']
                if q!='glb':commands+=[str(d/'One moment.blend')]
                commands+=['--python-exit-code','3','--python']
                if q=='files':commands+=[sys.argv[2],'--',str(d)]
                else:commands+=[str(d/'Source/one_moment.py'),'--',q,str(d)]
                x=subprocess.run(commands,cwd=d,text=True,capture_output=True,encoding='utf-8',errors='replace',timeout=120)
                assert not x.returncode,(x.stdout[-1500:],x.stderr[-1500:])
                print(q,x.stdout[-370:])
                if q=='files':assert '"external_file_findings": []' in x.stdout
            put(OUT/'cranial/section_kit.json',dict(archive=z.name,bytes=z.stat().st_size,sha=sha(z),checked=files))
if __name__=='__main__':
    import sys
    make()
