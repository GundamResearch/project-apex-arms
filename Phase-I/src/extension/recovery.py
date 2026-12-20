"""Separate post-hoc audit of disk warnings. No primary results are overwritten."""
from plan12 import *
from concurrent.futures import ThreadPoolExecutor
from monitor import Meter
import argparse,csv,io
DST=RES/'disk_recovery'
def jobs(group):
    if group in ARMS:
        for r in readtab(OUT/'reduction'/group/'endpoints.csv'):
            if int(r['nonconv']):
                l='_'.join([group,r['case'],r['cell'],r['law'],r['axis']])
                yield OUT,l,10.
    else:
        for r in readtab(RES/'transfer13'/(group+'_runs.csv')):
            if int(r['nonconv']):yield RES/'transfer13',r['trial'],float(r['seconds'])
def check(t):
    (d,label,seconds),kind=t
    old=d/'runs'/label;prev=readj(old/'meta.json')
    root=d/'inputs'/prev.get('key',label.rsplit('_',2)[0])
    xml=gzip.decompress((root/'configuration.xml.gz').read_bytes());us=prev['us']
    exe=EXE/f"retry_{prev['mode']}.exe"
    folder=DST/label/kind;folder.mkdir(parents=True,exist_ok=True)
    stamp=[sha(exe),sha(old/'meta.json'),sha(root/'configuration.xml.gz'),sha(__file__)]
    if (folder/'meta.json').exists()and readj(folder/'meta.json')['stamp']==stamp:return readj(folder/'meta.json')
    with tempfile.TemporaryDirectory(dir=W,prefix='recovery_')as p:
        w=Path(p);(w/'src.xml').write_bytes(xml)
        env=dict(os.environ,APEX_CONE_EPS='1e-11')
        if kind=='passive':env['APEX_DISK_OBSERVE']='1'
        else:env.pop('APEX_DISK_OBSERVE',None)
        y=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit',str(seconds),'--runTimeLimit','2'],cwd=w,env=env,timeout=540,capture_output=True,check=True)
        log=y.stdout+y.stderr;(folder/'solver.log').write_bytes(log)
        for name in ['disk_events.csv','disk.csv','summary.csv','bins.csv']:shutil.copyfile(w/name,folder/name)
    summ={k:float(v)for k,v in readtab(folder/'summary.csv')[0].items()}
    record=readtab(folder/'disk.csv')[0];bins=readtab(folder/'bins.csv')
    events=list(csv.reader((folder/'disk_events.csv').read_text().splitlines()))
    changes={k:v-prev[k]for k,v in summ.items()if v!=prev[k]}
    original=list(csv.DictReader(io.StringIO(gzip.decompress((old/'bins.csv.gz').read_bytes()).decode())))
    if kind=='passive':assert not changes and bins==original
    first=int(events[0][0]);one_per_step=int(record['contact_steps'])==int(summ['steps'])
    status=dict(label=label,kind=kind,stamp=stamp,steps=int(summ['steps']),seconds=summ['time_s'],first_index=first,time_bound_s=first*us*1.e-6,
        contact_each_step=one_per_step,error_before=float(events[0][3]),error_after=float(events[0][4]),sweeps=int(events[0][5]),
        counter=int(record['nonconv']),max_residual=float(record['relative_residual']),changed=changes,
        contact_abort=b'Failed due to contact abort'in log,early_1s_match=len(bins)>=4 and bins[:4]==original[:4],
        early_2s_match=len(bins)>=8 and bins[:8]==original[:8])
    writej(folder/'meta.json',status)
    print(label,kind,first,one_per_step,status['error_before'],status['error_after'],status['sweeps'],status['early_2s_match'],status['seconds'],flush=True)
    return status
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('group',nargs='+');o=a.parse_args()
    with Meter('rcheck_'+o.group[0],1.)as meter,ThreadPoolExecutor(3)as pool:
        for k in o.group:
            meter.stage=k
            schedule=list(jobs(k))
            info=list(pool.map(check,list(itertools.product(schedule,['passive','extended']))))
            obj=dict(group=k,rows=info,n=len(info),steps=sum(q['steps']for q in info))
            writej(DST/(k+'.json'),obj);checkpoint('retry_'+k,n=len(info),steps=obj['steps'])
            print(k,len(info),obj['steps'])
