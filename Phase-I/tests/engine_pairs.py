"""Local scientific regression across two independently linked Win64 programs.
Supply a rebuilt project folder from reproduce.py and an output directory.
"""
from pathlib import Path
import sys,os,subprocess,gzip,tempfile,hashlib,io,time,itertools,concurrent.futures
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
import pefile
def txt(p):
    exe=pefile.PE(str(p),fast_load=True)
    data=next(q for q in exe.sections if q.Name.startswith(b'.text')).get_data()
    exe.close()
    return hashlib.sha256(data).hexdigest()
def base_inputs():
    z=np.load(RES/'feedback/reference.npz')
    feedback=np.r_[1.05972657067207376,4.,.04,.05,.024,.1,z['weights'],z['bins'].ravel()].astype('<f8').tobytes()
    source=RES/'factorial/ode/Stan-H0_P00_box_local'
    stan=gzip.decompress((source/'configuration.xml.gz').read_bytes())
    import path_audit as pa
    with np.load(source/'trace.npz')as n:tr=dict(n)
    root=ET.fromstring(stan)
    key=[root.find("JOINT[@ID='"+k+"']") for k in pa.bones]
    planes=pa.planes(key,tr);n=len(planes)
    series=np.concatenate([tr['states'][:,:,:7].reshape(n,-1),planes.reshape(n,-1)],axis=1)
    inputs={'reference':stan,'raw':raw_gait().read_bytes(),'feedback':feedback,'path':series[::10].astype('<f8').tobytes()}
    for k in ['attitude','hip']:
        p=RES/k;num=readj(p/'selection.json')['elites']['RC3B-H0'][0]
        h=readtab(p/'genomes.csv')[num-1]
        gain=[float(h['x'+str(j)])for j in range(3,11 if k=='attitude'else 15)]
        inp=(p/'input.f64').read_bytes()+np.asarray(gain,dtype='<f8').tobytes()
        r=next(v for v in readtab(p/'check.csv')if int(v['num'])==num and v['key']=='RC3B-H0' and v['arm']=='P'and v['contact']=='box'
                   and v['wrap']=='original'and v.get('mode',v.get('on'))in ['True','full'])
        assert hashlib.sha256(inp).hexdigest()==r['code']
        inputs[k]=(gzip.decompress((p/'check'/r['id']/'configuration.xml.gz').read_bytes()),inp)
    return inputs
def trial(job):
    p,new,z=job
    nm=p.stem
    args=['-c','src.xml','--runTimeLimit','2']
    inputs={'src.xml':z['reference'],'trace.flag':b'50'}
    require={'motion.f64','summary.csv'}
    env=dict(os.environ,APEX_CONE_EPS='1e-11',APEX_ARC='48')
    duration='2.125'
    if nm.startswith('gaitsym'):
        inputs={'src.xml':z['raw']};args+=['-on','Trunk','-on','RightMidTarsusJoint','--score','score.dat']
        require={'Trunk.dump','RightMidTarsusJoint.dump','score.dat'}
    elif nm=='path_probe':
        inputs={'src.xml':z['reference'],'samples.f64':z['path'],'polylines.flag':b'1'};duration=''
        require={'intersections.f64','lengths.f64','polylines.f32'}
    elif nm.startswith(('attitude','hip')):
        branch=nm.split('_')[0]
        inputs['src.xml'],inputs['posture.f64']=z[branch]
        env['APEX_RETRY_ON']='1';duration='10'
        require.update({'sensors.f64','posture.csv'})
    elif nm=='axes':
        inputs['axes.flag']=b'1';require.add('axes.f64')
    elif any(q in nm for q in ['feedback','multirate','world','ground','power','couple','footprint']):
        inputs['feedback.f64']=z['feedback']
    if nm.startswith('retry'):env['APEX_RETRY_ON']='1'
    if duration:args+=['--simulationTimeLimit',duration]
    def run(f):
        with tempfile.TemporaryDirectory(prefix='solver_pair_',dir=W)as folder:
            d=Path(folder)
            for tag,b in inputs.items():(d/tag).write_bytes(b)
            prod=subprocess.run([str(f)]+args,cwd=d,check=True,env=env,capture_output=True,timeout=480)
            files={a.name:(a.stat().st_size,sha(a)) for a in d.iterdir() if a.is_file()and a.name not in inputs and a.suffix in ('.csv','.f64','.f32','.dump','.dat','.bin')}
            assert require<=files.keys() and all(files[h][0]>0 for h in require),(nm,files,prod.stderr[-230:])
            if 'summary.csv'in files:
                r=readtab(d/'summary.csv')[0];assert int(r['steps'])>1500
                time_s=float(r['time_s']);steps=int(r['steps'])
            elif nm.startswith('gaitsym'):
                with open(d/'Trunk.dump','rb')as fp:
                    head=fp.readline()
                    assert b'Time' in head or b'time' in head
                    steps=sum(1 for line in fp if line.strip())
                with open(d/'RightMidTarsusJoint.dump','rb')as fp:
                    assert sum(1 for line in fp if line.strip())-3 == steps
                time_s=steps*.0001
            else:time_s=0.;steps=0
            return files,time_s,steps
    t=time.perf_counter();a,sec,steps=run(p);b,sec2,steps2=run(new)
    keys=sorted(set(a)|set(b))
    results=[dict(exe=p.name,output=k,original=a.get(k,[None,None])[1],rebuilt=b.get(k,[None,None])[1],bytes=a.get(k,[0])[0],same=a.get(k)==b.get(k)) for k in keys]
    x,y=sha(p),sha(new);i,j=txt(p),txt(new)
    row=dict(exe=p.name,original=x,rebuild=y,match=x==y,original_text=i,rebuild_text=j,text_match=i==j,
         xml_sha256=hashlib.sha256(inputs['src.xml']).hexdigest(),input_sha256=hashlib.sha256(b''.join(inputs[k] for k in sorted(inputs))).hexdigest(),
         time_s=sec,steps=steps,results=len(results),identical=sum(r['same']for r in results),same=a==b and sec==sec2 and steps==steps2,seconds=time.perf_counter()-t)
    print(nm,row['same'],steps,[k for k in keys if a.get(k)!=b.get(k)],flush=True)
    return row,results
def main(base,dest):
    start=time.perf_counter();base=base.resolve(strict=True);dest.mkdir(exist_ok=True,parents=True)
    assert base!=ROOT and (base/'schedule.json').exists()
    p=ROOT/'third_party';q=base/'third_party'
    z=base_inputs()
    names=sorted(p.glob('*.exe'))
    assert len(names)==41==len(list(q.glob('*.exe')))
    with concurrent.futures.ThreadPoolExecutor(10) as pool:
        data=list(pool.map(trial,[(i,q/i.name,z)for i in names]))
    runs=[d[0]for d in data];files=sum([d[1]for d in data],[])
    table(dest/'engine_cases.csv',runs);table(dest/'engine_outputs.csv',files)
    summary=dict(n=len(runs),binaries=sum(a['match']for a in runs),code=sum(a['text_match']for a in runs),
                 identical=sum(a['same']for a in runs),files=len(files),matched=sum(a['same']for a in files),bytes=sum(a['bytes']for a in files),
                 steps_per_set=sum(a['steps']for a in runs),elapsed=time.perf_counter()-start)
    writej(dest/'engine_compare.json',summary);print(summary)
    assert summary['identical']==summary['n'] and summary['matched']==summary['files']
if __name__=='__main__':
    folder=Path(sys.argv[1])
    main(folder,Path(sys.argv[2])if len(sys.argv)>2 else folder/'audit')
