"""Post-hoc audit of support multiplicity, keeping all parent integrations intact.
No repositioning of the rendered skeleton or the other GEOM sensors.
"""
from common import *
import gzip,tempfile,subprocess,argparse,re,itertools,xml.etree.ElementTree as ET,collections
from concurrent.futures import ThreadPoolExecutor
from monitor import Meter
import multirate as mt
from multirate import fb
from scipy.spatial.transform import Rotation
OUT=RES/'foot_nodes'
ARMS='NMUHDIR'
PAT=re.compile(rb'<GEOM\b[^>]*\bID="(?:Right|Left)Foot[^"]+"[^>]*/>')
FREE=re.compile(rb'<JOINT\b[^>]*ID="TrunkFloatingHinge"[^>]*/>')
def geom(x):return ET.fromstring(x).attrib
def value(s):return np.array([float(t) for t in s.split()[1:]])
def setvalue(s,k,v):
    a,n=re.subn((' '+k+'="[^"]+"').encode(),(' '+k+'="'+v+'"').encode(),s)
    assert n==1
    return a
def transform(xml,label):
    assert label in ARMS
    cells=PAT.findall(xml);assert len(cells)==24
    assert len(set(geom(o)['Position']for o in cells))==22
    replacements={}
    for side in ('Left','Right'):
        idx=[o for o in cells if geom(o)['ID'].startswith(side)]
        d={geom(o)['ID']:o for o in idx}
        assert len(d)==12
        a,b,c=[d[side+'FootDigit4Contact'+str(i)]for i in [1,2,3]]
        p,q=geom(a),geom(b)
        assert p.pop('ID')!=q.pop('ID') and p==q
        assert float(p['Radius'])==.005 and float(p['SpringConstant'])==1.e6 and float(p['DampingConstant'])==1.e4
        if label=='R':replacements.update(zip(idx,idx[::-1]))
        if label in 'MU':replacements[b]=b''
        if label in 'MH':
            f=2 if label=='M'else .5
            for u in ([a]if label=='M'else[a,b]):
                replacements[u]=setvalue(setvalue(u,'SpringConstant',str(int(f*1e6))),'DampingConstant',str(int(f*1e4)))
        if label in 'DI':
            x=value(p['Position']);v=value(geom(c)['Position'])-x
            def pos(y):return p['BodyID']+' '+' '.join(f'{k:.17e}'for k in y)
            if label=='D':
                v*=.005/np.linalg.norm(v)
                replacements[a]=setvalue(a,'Position',pos(x-v))
                replacements[b]=setvalue(b,'Position',pos(x+v))
            else:replacements[b]=setvalue(b,'Position',pos(x+.5*v))
    new=PAT.sub(lambda m:replacements.get(m.group(0),m.group(0)),xml)
    assert (new==xml)==(label=='N')
    assert len(PAT.findall(new))== (22 if label in 'MU' else 24)
    return new
def schedule():
    keys=readj(RES/'multirate/protocol.json')['specimens']
    shots=[]
    for arm in ARMS:
        for c in ('S4','S5'):shots.append((arm,'source','Stan',c,'box','published',100))
    for arm in ARMS:
        for k,c,gnd in itertools.product(keys,['S4','G19'],['box','disk']):
            for md in ['local','published']:shots.append((arm,'hinge',k,c,gnd,md,100))
            shots.append((arm,'free',k,c,gnd,'local',100))
    for arm in ARMS:
        for k,gnd,md in itertools.product(['Stan-H0','NR30-H0','RC3B-H0'],['box','disk'],['local','published']):
            shots.append((arm,'hinge',k,'S4',gnd,md,50))
    assert len(set(shots))==len(shots)==770
    return shots
def textname(job):return '_'.join(map(str,job))
def inputs(job):
    arm,mode,k,c,gnd,md,us=job
    if mode=='source':xml=raw_gait(c[-1]).read_bytes()
    else:
        p=mt.sources(k,c,gnd,md)[0]
        xml=gzip.decompress((p/'configuration.xml.gz').read_bytes())
    if mode=='free':
        xml,n=FREE.subn(b'',xml);assert n==1
    if us==50:
        xml,n=re.subn(rb' IntegrationStepSize="[^"]+"',b' IntegrationStepSize="5e-5"',xml);assert n==1
    ref=xml
    xml=transform(xml,arm)
    exe=ROOT/'third_party'/(f'world_{gnd}.exe' if mode=='free'else f'multirate_{gnd}_{md}.exe')
    ctrl=np.r_[fb.BASE_T,4.,.04,.05,.024,.10,fb.WT,fb.BINS.ravel()].astype('<f8').tobytes() if c=='G19' else b''
    return xml,ref,exe,ctrl
def run(job):
    arm,mode,k,c,gnd,md,us=job
    folder=OUT/'cases'/textname(job)
    xml,ref,exe,ctrl=inputs(job)
    sig=hashlib.sha256(xml+ctrl+sha(exe).encode()+sha(__file__).encode()).hexdigest()
    path=folder/'meta.json'
    if path.exists() and readj(path)['signature']==sig:return readj(path)
    folder.mkdir(exist_ok=True,parents=True)
    t=time.perf_counter()
    dt=us*1e-6
    args=[str(exe),'-c','src.xml','--runTimeLimit','2']
    if mode!='source':args+=['--simulationTimeLimit','10']
    with tempfile.TemporaryDirectory(prefix='node_',dir=W)as td:
        w=Path(td)
        (w/'src.xml').write_bytes(xml)
        (w/'trace.flag').write_text(str(5000//us))
        if ctrl:(w/'feedback.f64').write_bytes(ctrl)
        pr=subprocess.run(args,cwd=w,capture_output=True,timeout=750,env=dict(os.environ,APEX_CONE_EPS='1e-11'))
        log=pr.stdout+pr.stderr
        (folder/'solver.log').write_bytes(log)
        pr.check_returncode()
        s={a:float(b)for a,b in readtab(w/'summary.csv')[0].items()}
        nc=0;res=0.
        if gnd=='disk':
            d=readtab(w/'disk.csv')[0]
            nc=int(d['nonconv']);res=float(d['relative_residual'])
        if ctrl:
            v={a:float(b)for a,b in readtab(w/'control.csv')[0].items()}
            assert v['lag_updates']==25 and v['max_abs_delta']<.100000001
            writej(folder/'controller.json',v)
        route=sum(len(a.read_text().splitlines())for a in w.glob('*_invalid.txt'))
        x=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
        names=[ln.split()[1]for ln in(w/'layout.txt').read_text().splitlines()if ln.startswith('body ')]
        assert len(names)==21 and np.isfinite(x).all()
        q=x[:,1:274].reshape(-1,21,13)[:,names.index('Trunk'),:7]
        head=tail=0.
        if mode=='free':
            aux=np.fromfile(w/'world.f64','<f8').reshape(-1,26)
            assert len(aux)==s['steps']and not aux[:,19].any()
            head,tail=aux[:,[22,25]].sum(axis=0)*dt
        np.savez_compressed(folder/'sample.npz',time=x[:,0],trunk=q,stress=x[:,274:280],grf=x[:,280:290])
        peak=max(s['peak'+str(i)]for i in range(6))
        if arm=='N':
            if mode=='source':
                assert s['steps']==[36035,100001][int(c[-1])-4],s
                assert abs(readj(RES/'gait'/(c[-1]+'_run.json'))['score_m']-s['travel_m'])<1e-7
            elif mode=='free':
                base=RES/'world/free'/('_'.join([k,c,gnd]))
                with np.load(base/'trace.npz')as a:assert np.array_equal(a['states'][:,list(a['bodies']).index('Trunk'),:7],q)
                data=readj(base/'audit.json')
                assert s['steps']==data['steps']and peak==data['peak']
            else:
                code='_'.join([k,c,gnd,md,str(us)])
                src=RES/'multirate/runs'/code
                z=readj(src/'meta.json')
                assert s['steps']==z['steps'] and peak==z['peak'] and s['travel_m']==z['travel_m']
                if md=='local':
                    with np.load(src/'sample.npz')as a:assert np.array_equal(a['trunk'],q[:,:3])
    complete=bool(s['time_s']>=10-2.e-6 and not s['invalid'] and b'Failed' not in log)
    upright=bool(s['min_z']>=2. and s['max_sin_pitch']<.38 and s['min_vx']>0 and s['max_abs_y']<=1.05)
    speed=abs(s['mean_mps']/5.56-1.)<=.03
    matched=complete and upright and speed and not route and not nc
    r=dict(id=folder.name,arm=arm,mode=mode,key=k,control=c,contact=gnd,axis=md,us=us,
        peak=peak,complete=complete,upright=upright,speed_ok=speed,route=route,nonconv=nc,residual=res,matched=matched,passed=matched and peak<=100.,
        head_Ns=head,tail_Ns=tail,**s,elapsed_s=time.perf_counter()-t,signature=sig,xml=hashlib.sha256(xml).hexdigest(),
        unmodified=hashlib.sha256(ref).hexdigest(),sample=sha(folder/'sample.npz'))
    writej(path,r);return r
def main(threads):
    fb.set_reference();t=time.perf_counter()
    cases=schedule()
    protocol=dict(id='foot_nodes',inputs=sha(ROOT/'docs/接触球重合.md'),jobs=cases,primary='robust to 7 conditions including original',
                  reference=sha(fb.DATA),sources={c:sha(raw_gait(c))for c in ['4','5']},
                  programs={p.name:sha(p)for p in (ROOT/'third_party').glob('*.exe') if p.stem.startswith(('world_','multirate_'))})
    p=OUT/'protocol.json'
    if p.exists():assert readj(p)==json.loads(json.dumps(protocol))
    else:writej(p,protocol);checkpoint('foot_nodes_lock',sha=sha(p),cases=len(cases))
    rows=[]
    with Meter('foot_nodes',.9)as m,ThreadPoolExecutor(threads)as pool:
        for lo,hi in [(0,14)]+[(i,i+96)for i in range(14,686,96)]+[(686,770)]:
            m.stage=textname(cases[lo])[:9]
            part=list(pool.map(run,cases[lo:hi]))
            rows.extend(part)
            table(OUT/'runs.csv',rows)
            print(lo,hi,m.stage,'complete',sum(r['complete']for r in part),'elapsed',time.perf_counter()-t,flush=True)
    assert len(rows)==770
    v=dict(n=len(rows),steps=sum(int(r['steps'])for r in rows),duration=time.perf_counter()-t,nonconv=sum(r['nonconv']for r in rows))
    writej(OUT/'summary.json',v);checkpoint('foot_nodes',**v);print(v)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--threads',type=int,default=24);q=a.parse_args();main(q.threads)
