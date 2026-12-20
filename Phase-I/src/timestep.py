"""Step-size perturbation, preserving the drivers. A diagnostic relaxed-threshold case is separate."""
from common import *
from concurrent.futures import ThreadPoolExecutor
import xml.etree.ElementTree as E
import re,subprocess
def run(case):
    k,scale,duration,limit=case
    folder=W/('dt_'+str(k)+'_'+str(scale)+'_'+str(limit))
    folder.mkdir(exist_ok=True)
    raw=raw_gait(k).read_text('utf8')
    orig=E.fromstring(raw)
    cycle=float(orig.find('DRIVER').get('CycleTimes').split()[0])
    ref_limit=float(orig.find("JOINT[@Type='Fixed']").get('StressLimit'))/1e6
    if duration==0:duration=cycle*2
    h=1e-4*scale
    raw=re.sub(r' IntegrationStepSize="[^"]+"',f' IntegrationStepSize="{h:.16g}"',raw)
    if limit is not None:
        raw=re.sub(r' StressLimit="[^"]+"',f' StressLimit="{limit*1e6:.16g}"',raw)
    (folder/'run.xml').write_text(raw,'utf8')
    start=time.perf_counter()
    cmd=[ROOT/'third_party/gaitsym2016.exe','-c','run.xml','--simulationTimeLimit',str(duration),'--score','score.dat','-on','RightMidTarsusJoint','-on','LeftMidTarsusJoint']
    p=subprocess.run(cmd,cwd=folder,capture_output=True,timeout=500,check=True)
    txt=(p.stdout+p.stderr).decode('utf8','replace')
    elapsed=time.perf_counter()-start
    out=RES/'timestep';out.mkdir(exist_ok=True)
    name=folder.name
    (out/(name+'.log')).write_text(txt,'utf8')
    score=float(np.fromfile(folder/'score.dat','<f8')[0])
    series=[np.loadtxt(folder/(side+'MidTarsusJoint.dump'),skiprows=3,usecols=[0,18,19]) for side in ('Right','Left')]
    arr=np.c_[series[0],series[1][:,1:]]
    np.savez_compressed(out/(name+'.npz'),time_Rmin_Rmax_Lmin_Lmax=arr)
    stop=float(arr[-1,0]);n=len(arr)
    rec=dict(case=name,source=k,step_s=h,target_s=duration,actual_s=stop,steps=n,threshold_MPa=limit or ref_limit,diagnostic_changed_threshold=limit is not None,
             met_peak5_MPa=float(abs(arr[:,1:]).max()*1e-6),travel_m=score,speed=score/stop,completed=abs(stop-duration)<1.05*h,wall_s=elapsed,
             status=txt.splitlines()[0] if 'Failed' in txt else 'completed' if abs(stop-duration)<1.05*h else 'other')
    writej(out/(name+'.json'),rec)
    print(name,rec['completed'],stop,rec['speed'],rec['met_peak5_MPa'],flush=True)
    return rec
if __name__=='__main__':
    cases=[(k,h,0,None) for k in [4,5] for h in [.5,.8,1,1.25,2]]+[(4,1,10,200),(5,1,10,100)]
    with ThreadPoolExecutor(10) as pool:rows=list(pool.map(run,cases))
    table(RES/'gait_steps.csv',rows)
    checkpoint('timestep',runs=len(rows),steps=sum(r['steps'] for r in rows))