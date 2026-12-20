"""Matched replay check for the extra passive stress recorder, with no new designs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
import paired_segments as ps
from monitor import Meter
import re,gzip,itertools,tempfile,subprocess
from concurrent.futures import ThreadPoolExecutor
def check(args):
    (c,u),b,g,m=args
    ref,repair=ps.locate(c,'S4',u,b,g,m)
    archived=readj(ref/'meta.json');r=archived.get('summary',archived)
    inp=RES/'joint_check/ode'/f'{ps.BODIES[b]}_{c}_{g}_{m}'
    raw=gzip.decompress((inp/'configuration.xml.gz').read_bytes())
    if u!=100:raw=re.sub(rb' IntegrationStepSize="[^"]+"',f' IntegrationStepSize="{u/1e6:.17g}"'.encode(),raw)
    exe=ROOT/'build/factor12'/f'{g}_{m}.exe'
    env=dict(os.environ,APEX_CONE_EPS='1e-11',APEX_BOX_FULL='1');env.pop('APEX_BOX_PASSIVE',None)
    with tempfile.TemporaryDirectory(dir=W,prefix='wincheck_')as d:
        w=Path(d);(w/'src.xml').write_bytes(raw)
        p=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit','10','--runTimeLimit','2'],cwd=w,capture_output=True,env=env,timeout=600,check=True)
        s={k:float(v)for k,v in readtab(w/'summary.csv')[0].items()}
        z=readtab(w/'bins.csv');n=len(z)
        assert n==int(s['steps'])//(250000//u),(args,s,n)
        assert all(int(q['end_step'])==(i+1)*(250000//u)for i,q in enumerate(z))
        assert all(max(float(q[f's{j}'])for q in z)<=s[f'peak{j}']for j in range(6))
        diff={k:s[k]-r[k] for k in s if k in r and r[k]!=s[k]}
        assert not diff,(args,diff)
        assert set(['steps','time_s','travel_m','mean_mps','mechanical_J','metabolic_J']+[f'peak{k}' for k in range(6)]).issubset(r)
        return dict(case=c,us=u,body=b,law=g,projection=m,reference=str(ref.relative_to(ROOT).as_posix()),
            archived_corrected=repair,source=sha(ref/'meta.json'),binary=sha(exe),matching_fields=len(set(s)&set(r)),steps=s['steps'],windows=n,peak=max(s[f'peak{j}']for j in range(6)),identical=True)
if __name__=='__main__':
    jobs=list(itertools.product([(c,100)for c in 'P20 P13 Q17 P01 Q31'.split()]+[('P20',50)],ps.BODIES,ps.LAWS,['published','local']))
    t=time.perf_counter()
    with Meter('windows12',1.)as meter,ThreadPoolExecutor(22)as pool:
        meter.stage='archived'
        rows=list(pool.map(check,jobs))
    table(RES/'factor12/archived_replay.csv',rows)
    data=dict(n=len(rows),steps=int(sum(q['steps'] for q in rows)),time=time.perf_counter()-t,identical=True)
    print(data);writej(RES/'factor12/archived_replay.json',data);checkpoint('recorder_validation',**data)
