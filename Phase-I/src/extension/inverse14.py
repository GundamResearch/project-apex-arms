"""I14. Recover load histories, retain only affine witnesses on the requested dose interval.
Each stored row has units MPa at the corresponding unscaled reference area.
"""
from plan12 import *
import io,argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from scipy.signal import sosfilt,butter
from margin_capture import matrix,resolve,stencil
from paired_factor import board,qr_kernel
from monitor import Meter
HOME=RES/'inverse14';GRAD=RES/'gradient14'
POLICY=ROOT/'docs/Inverse14.md'
NAMES=readj(RES/'paired_segments/summary.json')['order']
MULT=dict(shank=-1.,thigh=139./154.)
BASE=dict(shank=.022625,thigh=.02205)
def geometry(d,b):
    y=ET.fromstring(gzip.decompress((d/'inputs'/f'N_P01_{b}'/'configuration.xml.gz').read_bytes()))
    out={}
    for j,n in enumerate(NAMES):
        if j%3==1:continue
        r='shank' if j%3==0 else 'thigh'
        s,B=matrix(y,n);v,a=board(B)
        k=qr_kernel(v,BASE[r])
        assert np.ptp(k[0,:])<1e-14 and abs(k[0,0]-1e-6/BASE[r])<1e-12
        out[j]=(s,v,a,k,r)
    return out
GEO=None
def checkgeom():
    global GEO
    GEO=geometry(OUT,'R')
    for src,b,z in [(OUT,'S',0.),(OUT,'R',.24)]+[(GRAD,b,f)for b,f in readj(GRAD/'protocol.json')['levels'].items()]:
        for j,(s,v,a,k,r) in geometry(src,b).items():
            g=GEO[j]
            assert abs(a/BASE[r]-1-MULT[r]*z)<1e-11 and abs(s-g[0]).max()<1e-9
            if b!='S':assert abs(v-g[1]).max()<1e-10
def lines(b,c,lo,hi):
    # In a maximum of affine functions the optimum at interior x is certified
    # by evaluating at the crossing of the two active endpoint lines.
    def peak(x):return int(np.argmax(b+c*x))
    i=peak(lo);j=peak(hi);idx={i,j};pairs=[(i,j,lo,hi)]
    while pairs:
        l,r,u,v=pairs.pop()
        if l==r:continue
        if c[r]<=c[l]:continue
        x=float((b[l]-b[r])/(c[r]-c[l]))
        if not u<x<v:continue
        q=peak(x)
        if q in (l,r) or b[q]+c[q]*x-max(b[l]+c[l]*x,b[r]+c[r]*x)<2.e-11:continue
        assert c[l]<c[q]<c[r]
        idx.add(q)
        pairs.extend(((l,q,u,x),(q,r,x,v)))
    return sorted(idx)
def recapture(key):
    case,body,law=key
    name='N_'+case+'_'+body;label=name+'_'+law
    target=HOME/'runs'/label;target.mkdir(exist_ok=True,parents=True)
    src=OUT/'inputs'/name/'configuration.xml.gz'
    exe=EXE/(law+'_local.exe')
    refs=[OUT/'runs'/(label+'_'+m)/'bins.csv.gz' for m in AXES]
    fp=dict(input=sha(src),exe=sha(exe),solver=[sha(x)for x in refs],script=sha(__file__),
      plan=sha(POLICY),profile=sha(OUT/'inputs/N_P01_R/configuration.xml.gz'),transform=sha(ROOT/'src/margin_capture.py'),
      qr=sha(ROOT/'src/paired_factor.py'))
    dest=target/'summary.json'
    if dest.is_file():
        info=readj(dest)
        if info['input']==fp:return info
    blob=gzip.decompress(src.read_bytes());tree=ET.fromstring(blob)
    with tempfile.TemporaryDirectory(dir=W,prefix='replayI_')as temp:
        w=Path(temp);(w/'src.xml').write_bytes(blob);(w/'axes.flag').touch()
        env=dict(os.environ,APEX_CONE_EPS='1e-11',APEX_BOX_FULL='1')
        env.pop('APEX_BOX_PASSIVE',None)
        p=subprocess.run([exe,'-c','src.xml','--simulationTimeLimit','2','--runTimeLimit','2'],cwd=w,env=env,capture_output=True,check=True,timeout=600)
        raw=np.fromfile(w/'axes.f64','<f8').reshape(-1,6,19)
        steps=len(raw);digest=sha(w/'axes.f64')
        assert steps==int(readtab(w/'summary.csv')[0]['steps'])and 20000<=steps<=20001
        raw=raw[:20000,:,:];(target/'solver.log').write_bytes(p.stdout+p.stderr)
        assert [x.split()[1]for x in(w/'layout.txt').read_text().splitlines()if x.startswith('shaft ')]==NAMES
        with gzip.open(refs[1],'rt')as f:assert readtab(w/'bins.csv')==list(csv.DictReader(f))[:8]
    oracle=[]
    for path in refs:
        with gzip.open(path,'rt')as f:oracle.append(list(csv.DictReader(f))[:8])
    diag=check=err=0.;signals={};parents={}
    sos=butter(2,5.,fs=1.e4,output='sos')
    for j,n in enumerate(NAMES):
        s,w=matrix(tree,n);F=resolve(raw[:,j,:],s)
        err=max(err,float(abs(F[:,1,:]-raw[:,j,15:19]).max()))
        filtered=sosfilt(sos,F[:,:,:3],axis=0)
        slopes=stencil(w)*1.e-6
        for i,m in enumerate(AXES):
            X=np.ascontiguousarray(filtered[:,i,:]);sig=X@slopes
            bybin=abs(sig).reshape(8,-1).max(1)
            diag=max(diag,max(abs(float(t[f's{j}'])-k)for t,k in zip(oracle[i],bybin)))
            if j%3==1:continue
            sg,v,a,B,r=GEO[j]
            assert abs(sg-s).max()<1e-9
            if i==0:
                pts,area=board(w)
                if body=='R':assert abs(pts-v).max()<1e-10
                assert abs(area/BASE[r]-1-(MULT[r]*.24 if body=='R'else 0.))<1e-9
            per=X[:,1:]@B[1:]
            vmin=-per.min(axis=1);vmax=per.max(axis=1)
            assert min(vmin.min(),vmax.min())>-1.e-10
            u=X[:,0]*B[0,0]
            signals.setdefault(r,[]).extend([(u,vmax),(-u,vmin)])
            parents[r,j,i]=bybin.max()
    data=[]
    for r,mult in MULT.items():
        b,c=np.concatenate([np.stack(q).T for q in signals[r]]).T
        lo,hi=sorted((1.,(1.+mult*.24)**(-.5)))
        which=lines(b,c,lo,hi)
        seen=b[which];gain=c[which]
        for d in np.linspace(0.,.24,13):
            x=(1.+mult*d)**(-.5)
            peak=(seen+gain*x).max()*x*x
            check=max(check,abs(float((b+c*x).max()*x*x-peak)))
            if body=='R' and d==.24:
                check=max(check,abs(float(peak-max(v for (rr,_,_),v in parents.items() if rr==r))))
        for idx in which:
            k,t=divmod(idx,20000)
            data.append(dict(case=case,load=body,law=law,region=r,side=['left','right'][k//4],
               projection=AXES[(k//2)%2],step=t+1,sign=1-2*(k%2),axial=b[idx],bending=c[idx]))
    assert diag<1.e-5 and err<1e-4 and check<1.e-7,(label,diag,check,err)
    info=dict(input=fp,trial=label,raw=digest,steps=steps,used=len(raw),axis_error=err,stress_error=diag,
              envelope_error=check,witness=data)
    writej(dest,info)
    return info
def run(workers,sample):
    checkgeom()
    data=readtab(OUT/'reduction/N/outcomes.csv')
    cases=sorted(set.intersection(*[{r['case']for r in data if r['cell']==b and float(r['support'])>=2.}for b in 'SR']))
    assert len(cases)==108
    plan=list(itertools.product(cases,'SR',LAWS))
    if sample:plan=plan[:sample]
    rows=[];t=time.perf_counter()
    with Meter('inverse14'if not sample else 'i14probe',2.)as meter,ThreadPoolExecutor(workers)as pool:
        meter.stage='witness'
        for f in as_completed([pool.submit(recapture,q)for q in plan]):
            rows.append(f.result())
            if len(rows)%32==0 or len(rows)<3:print(len(rows),round(time.perf_counter()-t,1),flush=True)
    if sample:print(rows[0]['witness'][:2]);return
    rows=sorted(rows,key=lambda z:z['trial'])
    inner=[v for r in rows for v in r['witness']];table(HOME/'witness.csv',inner)
    stats=dict(n=len(rows),steps=sum(r['steps']for r in rows),seconds=sum(r['steps']for r in rows)/1e4,
      cases=len(cases),bins=len(rows)*6*2*8,witnesses=len(inner),lines=len(rows)*2*8*20000,
      errors={k:max(q[k]for q in rows)for k in ['stress_error','envelope_error','axis_error']},
      file=sha(HOME/'witness.csv'),policy=sha(POLICY),elapsed_s=time.perf_counter()-t)
    writej(HOME/'summary.json',stats)
    checkpoint('inverse14_replay',**stats);print(stats)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--threads',type=int,default=3);a.add_argument('--sample',type=int)
    arg=a.parse_args();run(arg.threads,arg.sample)
