"""Freeze paired motion inputs with exact covariance increments.

The legacy S bitmap stays in the integration as a common passive numerical
stop. The design enters motion only through physically admissible radial
second-moment changes. Smooth-section stress is recovered from the saved
wrenches. Body masses, centroids, drivers, contact spheres and all muscles
must compare exactly within each pair.
"""
from freeze23 import *
import gzip,subprocess,tempfile,xml.etree.ElementTree as ET
from scipy.stats import qmc
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'src'/'extension'))
import plan12 as base,ode,reference,morph
from monitor import Meter
EXE=base.EXE
LIVE=OUT/'live24'
BODIES=('S15','C')
CENTER=np.array([.925,1.,1.,1.,0.,0.,.5])
BROAD=np.array([.20,.05,.01,.1,.02,.02,.50])
COLUMNS=tuple(base.C.keys())
ORDER=('LeftMidShankJoint','LeftMidTarsusJoint','LeftMidThighJoint','RightMidShankJoint','RightMidTarsusJoint','RightMidThighJoint')
def dig(x):return hashlib.sha256(x).hexdigest()
def settings():
    keys=[]
    for block in range(1,9):
        for group,idx in [('main',2407100),('wide',2407200)]:
            seed=idx+block
            v=qmc.Sobol(7,scramble=True,seed=seed).random_base2(2)
            for pos,offset in enumerate(v,1):
                for name,mu in ([('P',.85),('Q',1.)] if group=='main' else [('W',.925)]):
                    r=CENTER.copy()
                    r[0]=mu
                    delta=BROAD if group=='wide' else np.array(list(base.SCALES.values()))
                    r+=delta*(2.*offset-1.)
                    c=f'{name}{(block-1)*4+pos:02d}'
                    keys.append(dict(case=c,block=block,position=pos,seed=seed,group=group,**dict(zip(COLUMNS,r.tolist()))))
    return keys
def path24(stem):return LIVE/'inputs'/stem/'configuration.xml.gz'
def tensor_change(data,body,fraction):
    tree=ET.ElementTree(ET.fromstring(data))
    cfg=tree.getroot()
    rows=[]
    assert 0.<=fraction<=1.
    for joint in cfg.findall("JOINT[@Type='Fixed']"):
        name=joint.get('ID')
        k=ORDER.index(name)
        if k%3==1:continue
        j=k if k>=3 else k+3
        z,area,_=reference.bitmap(joint)
        p=base.nvec(joint.get('StressBitmapPixelSize'))
        assert abs(p-.005).max()<1.e-12
        # Both reference and candidate use area integrals, including finite cells.
        old=z.T@z/len(z)+np.diag(p*p)/12.
        d=fixed(body,j)
        assert abs(d['A']*1.e-6-len(z)*area)<1e-11
        Ixx,Iyy,Ixy=d['I']
        if k<3:Ixy*=-1
        new=np.array([[Iyy,Ixy],[Ixy,Ixx]])/d['A']*1.e-6
        Q=morph.matq(joint.get('StressOrientation'))[:,:2]
        delta=Q@(new-old)@Q.T
        ids=[joint.get(v)for v in ('Body1ID','Body2ID')]
        pair=[cfg.find("BODY[@ID='"+i+"']")for i in ids]
        amount=fraction*float(morph.K[5 if j==5 else 6])/2.
        total=sum(float(b.get('Mass'))for b in pair)
        for b in pair:
            portion=amount*float(b.get('Mass'))/total
            I0=reference.moments(b)
            I=I0+portion*reference.cov2tensor(delta)
            eig=float(np.min(np.linalg.eigvalsh(reference.tensor2cov(I))))
            assert eig>0 and portion<=float(b.get('Mass'))
            b.set('MOI',ode.vec(morph.to_mom(I)))
            assert abs(reference.moments(b)-I).max()<1e-10
            rows.append(dict(shaft=name,piece=b.get('ID'),fraction=fraction,moved_kg=portion,
                     rel_change=np.linalg.norm(I-I0)/np.linalg.norm(I0),min_eig=eig,
                     Ixx=I[0,0],Iyy=I[1,1],Izz=I[2,2],Ixy=I[0,1],Ixz=I[0,2],Iyz=I[1,2]))
    assert len(rows)==8
    return ode.to_bytes(tree),rows
def without_tensor(raw):
    cfg=ET.fromstring(raw)
    assert len(cfg.findall('BODY'))==21 and len(cfg.findall('MUSCLE'))==78
    for b in cfg.findall('BODY'):b.set('MOI','-')
    return ET.tostring(cfg)
def generate():
    LIVE.mkdir(exist_ok=True,parents=True)
    settings0=settings()
    seeds={r['seed']for r in settings0}
    assert len(seeds)==16 and len(settings0)==96
    for f in (ROOT/'results').glob('*/protocol.json'):
        vals=jread(f)
        if isinstance(vals,dict) and isinstance(vals.get('seeds'),list):
            assert all(seed not in vals['seeds']for seed in seeds)
    cells=base.corners()
    a,opts=cells['S']
    base.ode.lens0('4')
    assert np.array_equal(np.array(a),ode.X0)
    jobs=[];items=[];tensors=[]
    for r in settings0:
        with tempfile.TemporaryDirectory(dir=base.W,prefix='xml24_')as t:
            raw,info=ode.build_xml(a,Path(t),threshold=400.,**{key:r[key]for key in COLUMNS})
        stripped=without_tensor(raw)
        for b in BODIES:
            xml,stats=tensor_change(raw,b,r['tensor_fraction'])
            assert without_tensor(xml)==stripped
            val=base.inspect(xml)
            assert abs(val['muscle_volume']-3.412272089296229)<1.e-8
            for u in stats:tensors.append(dict(case=r['case'],body=b,**u))
            for arm in ('N','K')if r['position']==1 else ('N',):
                x=base.proc(xml,arm)
                stem=f"{arm}_{r['case']}_{b}"
                f=path24(stem)
                if f.exists():assert gzip.decompress(f.read_bytes())==x
                else:
                    f.parent.mkdir(exist_ok=True,parents=True)
                    f.write_bytes(gzip.compress(x,compresslevel=5,mtime=0))
                sig=dig(x)
                items.append(dict(stem=stem,locomotor_hash=dig(without_tensor(x)),sha256=sig,**val))
                for law in ('box','disk'):
                    engine=EXE/(law+'_local.exe')
                    jobs.append(dict(arm=arm,case=r['case'],body=b,us=100 if arm=='N'else 50,law=law,
                        stem=stem,group=r['group'],block=r['block'],position=r['position'],seed=r['seed'],source_sha=sig,
                        binary=engine.relative_to(ROOT).as_posix(),exe_sha=sha(engine),trial=f'{stem}_{law}'))
    assert len(jobs)==480
    jobs.sort(key=lambda j:(j['arm']!='N',j['block'],j['position'],j['case'],j['law'],j['body']))
    rec=dict(protocol=sha(HERE/'protocols/24_holdout.md'),script=sha(__file__),maps=sha(OUT/'23_contours.json'),
             engine=sha(Path(ode.__file__)),recorder=sha(Path(__file__).with_name('motion24.py')),
             settings=settings0,jobs=jobs)
    p=LIVE/'lock.json'
    if p.exists():assert rec==jread(p)
    else:
        assert not (LIVE/'runs').exists()
        djson(p,rec)
    for n,tab in [('settings',settings0),('inputs',items),('inertia',tensors)]:
        csvout(LIVE/(n+'.csv'),tab)
    print('Inputs locked',sha(p),len(jobs),'proposed integrations')
    for b in BODIES:
        print(b,'max tensor increment',max(r['rel_change']for r in tensors if r['body']==b))
if __name__=='__main__':generate()
