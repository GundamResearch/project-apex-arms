"""Portable small review archive under the model library."""
from io_apex import *
import zipfile,subprocess,tempfile,sys,time
from pathlib import PurePosixPath
lib=Path(os.environ['APEX_LIB'])
W=Path(os.environ['APEX_WORK'])
K=lib/'outputs'
NAME='APEX Referee'
def pack():
    d=lib/'Source/Review'
    review=ROOT/'src/referee'
    paths={p.name:p for p in review.iterdir() if p.suffix in ['.py','.md','.txt']}
    paths.update({'bone_envelope.py':ROOT/'src/bone_envelope.py','data/declared.json':d/'declared.json','data/rig.npz':d/'rig.npz'})
    extra=ROOT/'src/observations'
    paths.update({p.name:p for p in extra.iterdir() if p.suffix in ['.py','.md']})
    paths.update({p:ROOT/'src'/p for p in ['axis_precision.py','cap_geometry.py']})
    target=K/(NAME+'.zip');temp=W/'tmp'/(NAME+'.zip')
    def save(z,name,b):
        assert '..' not in PurePosixPath(name).parts and not PurePosixPath(name).is_absolute()
        item=zipfile.ZipInfo(NAME+'/'+name,(2026,12,20,0,0,0))
        item.external_attr=0o100644<<16;item.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(item,b)
    with zipfile.ZipFile(temp,'w') as z:
        hashes=[]
        for k in sorted(paths):
            data=paths[k].read_bytes()
            if k=='README.md':
                data+=b'\n\n### Movement and feedback supplement\n\nAlso run `python observe.py` for the full motion-error and contact-sensing audit. See OBSERVATIONS.md.\n'
            save(z,k,data)
            hashes.append(hashlib.sha256(data).hexdigest()+'\t'+k+'\n')
        save(z,'SHA256.tsv',''.join(hashes).encode())
    with zipfile.ZipFile(temp) as z:assert z.testzip() is None
    return temp
def test(target):
    started=time.perf_counter()
    data=dict(name=target.name,sha256=sha(target),bytes=target.stat().st_size)
    print(data,flush=True)
    with tempfile.TemporaryDirectory(dir=W/'tmp',prefix='审校 独立测试 ') as tmp:
        with zipfile.ZipFile(target) as z:z.extractall(tmp)
        spot=Path(tmp)/NAME
        env=os.environ.copy()
        for k in list(env):
            if k.startswith('APEX_') or k in ['PYTHONPATH','CUDA_PATH']:env.pop(k)
        # Minimal imports with isolated Python. Deny cross-imports of project scripts.
        import numpy,flint
        paths=list(dict.fromkeys(str(Path(x.__file__).resolve().parents[1]) for x in (numpy,flint)))
        code='import runpy,sys,os;sys.path=[os.getcwd()]+sys.path+'+repr(paths)+';runpy.run_path("run.py",run_name="__main__");assert not any(k in sys.modules for k in ["cupy","scipy","pandas","torch","io_apex"])'
        subprocess.run([sys.executable,'-B','-I','-u','-c',code],cwd=spot,env=env,check=True)
        subprocess.run([sys.executable,'-B','-I','-u','-c',code.replace('run.py','observe.py')],cwd=spot,env=env,check=True)
        # Also test a deliberately changed input against the manifest.
        modified=spot/'data/declared.json';modified.write_bytes(modified.read_bytes()+b'\n')
        b=subprocess.run([sys.executable,'-B','-I','-c',code],cwd=spot,env=env,capture_output=True)
        assert b.returncode and b'ValueError: data/declared.json' in b.stderr
        data.update(seconds=time.perf_counter()-started,altered_manifest_rejected=True,offline_inputs=True,
             results={x.name:sha(x) for x in (spot/'replay').glob('*.json')})
    assert all((p+str(144)+'.json') in data['results'] for p in ['sensor_','both_','caps_','radial_'])
    target.replace(K/target.name)
    put(lib/'Validation/referee.json',data)
    print(data,flush=True)
if __name__=='__main__':test(pack())
