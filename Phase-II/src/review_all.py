"""Entry point for the stand-alone mechanical replication archive."""
import sys,os,subprocess,time
from pathlib import Path
if not __debug__:raise RuntimeError('Assertions are required')
HERE=Path(__file__).resolve().parent
STEPS=('run.py','observe.py','size_review.py','round_ready.py','critical_ready.py','critical_miss.py','critical_dual.py','critical_cross.py','mass_check.py')
def run():
    import flint,numpy
    if not (HERE/'SHA256.tsv').is_file():raise SystemExit('Use the extracted APEX Load directory.')
    from run import check
    check()
    deps=list(dict.fromkeys(str(Path(x.__file__).resolve().parents[1]) for x in [flint,numpy]))
    child='import os,runpy,sys;sys.path=[os.getcwd()]+sys.path+'+repr(deps)+';sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name="__main__");assert not any(k in sys.modules for k in ["cupy","scipy","pandas","torch","io_apex"])'
    t=time.perf_counter()
    for i,f in enumerate(STEPS,1):
        print('[%d/%d]'%(i,len(STEPS)),f,flush=True)
        subprocess.run([sys.executable,'-B','-I','-u','-c',child,f],cwd=HERE,check=True)
    print('PASS. All nine mechanical checks. %.1f s.'%(time.perf_counter()-t))
if __name__=='__main__':run()
