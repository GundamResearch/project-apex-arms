"""Portable small review archive under the model library."""
from io_apex import *
import zipfile,subprocess,tempfile,sys,time
from pathlib import PurePosixPath
lib=Path(os.environ['APEX_LIB'])
W=Path(os.environ['APEX_WORK'])
K=lib/'outputs'
NAME='APEX Load'
def pack():
    d=lib/'Source/Review'
    review=ROOT/'src/referee'
    paths={p.name:p for p in review.iterdir() if p.suffix in ['.py','.txt'] or p.name=='CREDIT.md'}
    paths.update({'bone_envelope.py':ROOT/'src/bone_envelope.py','data/declared.json':d/'declared.json','data/rig.npz':d/'rig.npz'})
    paths.update({p:ROOT/'src'/p for p in ['cap_geometry.py','size_wall.py','size_sweep.py','size_ready.py','size_review.py','round_ready.py','size_round.py']})
    paths['FIXED_DENSITY.md']=review/'README.md'
    paths.update({p.name:p for p in (ROOT/'src/observations').iterdir() if p.suffix in ['.py','.md']})
    paths.update({p:ROOT/'src'/p for p in ['axis_precision.py','threshold_negative.py','threshold_points.json',
         'critical_points.json','critical_ready.py','critical_miss.py','critical_dual.py','critical_cross.py','mass_check.py','review_all.py']})
    paths['README.md']=ROOT/'docs'/'APEX_Load.md'
    # The original referee entry point remains usable for the known-density companion.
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
        code='import runpy,sys,os;sys.path=[os.getcwd()]+sys.path+'+repr(paths)+';runpy.run_path("review_all.py",run_name="__main__");assert not any(k in sys.modules for k in ["cupy","scipy","pandas","torch","io_apex"])'
        subprocess.run([sys.executable,'-B','-I','-u','-c',code],cwd=spot,env=env,check=True)
        # Also test a deliberately changed input against the manifest.
        modified=spot/'data/declared.json';modified.write_bytes(modified.read_bytes()+b'\n')
        b=subprocess.run([sys.executable,'-B','-I','-c',code],cwd=spot,env=env,capture_output=True)
        assert b.returncode and b'ValueError: data/declared.json' in b.stderr
        data.update(seconds=time.perf_counter()-started,altered_manifest_rejected=True,offline_inputs=True,
             results={x.name:sha(x) for x in (spot/'replay').glob('*.json')})
    assert all((p+str(144)+'.json') in data['results'] for p in ['sensing_','preload_','weights_','separation_','limits_','decimal_forces_','decimal_limits_','decimal_spacing_','critical_lower_','critical_switches_','critical_forces_','critical_spacing_','mass_','critical_cross_','miss_','disc_','positive_','caps_','sensor_','radial_'])
    target.replace(K/target.name)
    put(lib/'Validation/load.json',data)
    print(data,flush=True)
if __name__=='__main__':test(pack())

