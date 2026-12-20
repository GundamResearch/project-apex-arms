"""Re-run the two published Stan GaitSym inputs with their unmodified limits.
The permanent data retain every shaft force/stress sample, plus bodies and ankle contacts at 200 Hz.
"""
from pathlib import Path
import csv,sys,subprocess,os,time,shutil,hashlib,json
import xml.etree.ElementTree as ET
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw'
legacy='--legacy' in sys.argv
OUT=ROOT/('results/gait2016' if legacy else 'results/gait')
OUT.mkdir(exist_ok=True)
def run(code):
    tmp=Path(os.environ['APEX_TEMP'])/(('solver16_' if legacy else 'solver_')+code)
    tmp.mkdir(exist_ok=True)
    f=RAW/f'peerj-05-3420-s00{code}.xml'
    assert ZipFile(RAW/'sellers_supp.zip').read(f.name)==f.read_bytes()
    x=ET.parse(f)
    exe=ROOT/'third_party'/('gaitsym2016.exe' if legacy else 'gaitsym2017.exe')
    bodies=[a.get('ID') for a in x.findall('BODY')]
    joints=[a.get('ID') for a in x.findall("JOINT[@Type='Fixed']")]
    feet=[a.get('ID') for a in x.findall("GEOM")]
    names=bodies+joints+feet
    cmd=[exe,'-c','source.xml','--score','score.bin']
    for n in names:cmd+=['-on',n]
    shutil.copyfile(f,tmp/'source.xml')
    start=time.perf_counter()
    p=subprocess.run(cmd,cwd=tmp,capture_output=True,timeout=600)
    elapsed=time.perf_counter()-start
    log=(p.stdout+p.stderr).decode('utf8',errors='replace')
    (OUT/(code+'.log')).write_text(log,'utf8')
    print(code,round(elapsed,2),log[:460],flush=True)
    p.check_returncode()
    score=np.fromfile(tmp/'score.bin',dtype='<f8')[0]
    (OUT/(code+'_run.json')).write_text(json.dumps(dict(code=code,source=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),time_s=elapsed,score_m=score,bodies=bodies,joints=joints,feet=feet,version=('GaitSym2016 Figshare 4700275.v1' if legacy else 'GaitSym_2017 7e908c1')+' CPU ODE 0.15 dDOUBLE -O2 ffp-contract=off'),indent=2),'utf8')
    keep(code)
def keep(code):
    tmp=Path(os.environ['APEX_TEMP'])/(('solver16_' if legacy else 'solver_')+code)
    z=json.loads((OUT/(code+'_run.json')).read_text())
    rec={}
    for n in z['joints']+z['bodies']:
        f=tmp/(n+'.dump')
        bone=n in z['joints']
        with f.open() as h:
            if bone:
                h.readline(); rec[n+'-section']=np.fromstring(h.readline(),sep='\t')
            rec['joint_keys' if bone else 'body_keys']=np.array(h.readline().strip().split())
            if bone:
                data=np.loadtxt(h)
            else:
                from itertools import islice
                data=np.loadtxt(islice(h,0,None,50))
            rec[n]=np.atleast_2d(data)
    nt=len(rec['Trunk']);n0=len(rec[z['joints'][0]])
    for side in ('Left','Right'):
        a=np.zeros((n0,5))
        for n in z['feet']:
            if not n.startswith(side): continue
            with (tmp/(n+'.dump')).open() as h:
                h.readline()
                for i,line in enumerate(h):
                    if i>=n0:break
                    words=line.split()
                    for j in range(int(words[8])):
                        idx=9+17*j
                        fx,fy,fz=map(float,words[idx+5:idx+8])
                        sign=1 if words[idx] !='Static_Environment' else -1
                        a[i]+=[sign*fx,sign*fy,sign*fz,sign*fz*float(words[idx+2]),sign*fz*float(words[idx+3])]
        rec[side+'GRF']=a
    rec['grf_keys']=np.array(['Fx','Fy','Fz','FzX','FzY'])
    np.savez_compressed(OUT/(code+'.npz'),**rec)
    print(code,nt,n0,'scores',z['score_m'],flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(keep if '--keep' in sys.argv else run,['4','5']))