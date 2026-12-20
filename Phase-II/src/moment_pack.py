"""Build a small Python-only kit from the checked study. Independently unpack, rerun and corrupt a copy."""
from io_apex import *
import zipfile,sys,os,shutil,subprocess,tempfile
from forces_table import FILE
BOOK=OUT/'cranial/book'
def pack():
    kit=ROOT/'reproduction/03_OneMoment.zip'
    code={s+'.py':ROOT/'src'/(s+'.py') for s in ['io_apex','forces_table','force_share','force_transfer','hidden_sites','moment_recheck']}
    files=code|{FILE:RAW/FILE,'alternatives.csv':INPUT/'cranial/alternatives.csv','README.md':ROOT/'paper/moment_kit.md'}
    manifest=dict(files={name:sha(path) for name,path in files.items()},tables={p.name:sha(p) for p in sorted(BOOK.iterdir()) if p.is_file()})
    assert len(manifest['tables'])==20
    with zipfile.ZipFile(kit,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for n,path in files.items():z.write(path,n)
        z.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
    with tempfile.TemporaryDirectory(prefix='moment check ') as t:
        d=Path(t)
        with zipfile.ZipFile(kit) as z:z.extractall(d)
        def test(dest):
            return subprocess.run([sys.executable,'-I','-B','-X','utf8',str(d/'moment_recheck.py'),str(d/dest)],cwd=d,timeout=60,
                        capture_output=True,text=True,encoding='utf8',errors='replace')
        v=test('replica')
        print(v.stdout.rstrip());assert v.returncode==0,v.stderr
        assert sorted(i.name for i in (d/'replica').glob('*'))==sorted(manifest['tables'])
        # The only file deliberately altered here is the temporary test copy.
        with (d/FILE).open('ab') as g:g.write(b'!')
        bad=test('different');assert bad.returncode and 'File differs' in bad.stderr and not (d/'different').exists()
    proof=dict(kit=kit.name,bytes=kit.stat().st_size,sha256=sha(kit),tables=len(manifest['tables']),unchanged=True,changed_rejected=True)
    print(proof);put(OUT/'cranial/verification.json',proof)
if __name__=='__main__':pack()
