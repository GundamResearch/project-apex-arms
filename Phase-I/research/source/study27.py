"""A paired factorial challenge. Recompute segment masses, segment moments,
whole-body centre and inertia at the common initial state before integration."""
from study25 import *
from map27 import fixed27, NAMES27, amount, KREF
from scipy.spatial.transform import Rotation
import map27
DATA27=OUT/'live27'
DESIGNS27=('S15','D27','E27','W27','F27')
L27=np.array([.000085,.0035,.0035,.005])
def path27(s):return DATA27/'inputs'/s/'configuration.xml.gz'
def bind27():
    motion24.path24=path27
    motion24.L=L27
def shared(raw):
    cfg=ET.fromstring(raw)
    assert len(cfg.findall('BODY'))==21 and len(cfg.findall('MUSCLE'))==78
    for b in cfg.findall('BODY'):
        b.set('MOI','-');b.set('Mass','-')
    return ET.tostring(cfg)
def audit_initial(raw):
    cfg=ET.fromstring(raw)
    mass=[];centre=[];terms=[];energy=0.;momentum=np.zeros(3)
    for b in cfg.findall('BODY'):
        m=float(b.get('Mass'))
        x=morph.xyz(b.get('Position'))
        v=base.nvec(b.get('LinearVelocity'));w=base.nvec(b.get('AngularVelocity'))
        R=morph.matq(b.get('Quaternion'))
        I=R@reference.moments(b)@R.T
        mass.append(m);centre.append(x);terms.append(I)
        energy+=.5*m*(v@v)+.5*w@I@w
        momentum+=m*v
    mass=np.array(mass);centre=np.array(centre)
    M=mass.sum();com=mass@centre/M
    d=centre-com
    Y=reference.cov2tensor((d.T*mass)@d)+np.sum(terms,axis=0)
    assert np.min(np.linalg.eigvalsh(reference.tensor2cov(Y)))>0.
    alt=sum((np.eye(3)*np.dot(x,x)-np.outer(x,x))*m+t for x,t,m in zip(centre,terms,mass))-M*reference.cov2tensor(np.outer(com,com))
    assert abs(alt-Y).max()<1e-7 and abs(M-7206.495718438044)<1e-8
    return dict(I_xx=Y[0,0],I_yy=Y[1,1],I_zz=Y[2,2],I_xy=Y[0,1],I_xz=Y[0,2],I_yz=Y[1,2],
               kinetic_J=energy,px=momentum[0],py=momentum[1],pz=momentum[2],mean_vx=momentum[0]/M)
def alter27(data,body,fraction):
    tree=ET.ElementTree(ET.fromstring(data));cfg=tree.getroot();rows=[]
    assert 0.<=fraction<=1.
    delta=0. if body=='S15' else float(NAMES27[body][0])
    for joint in cfg.findall("JOINT[@Type='Fixed']"):
        name=joint.get('ID');k=ORDER.index(name)
        if k%3==1:continue
        j=k if k>=3 else k+3
        z,area,_=reference.bitmap(joint)
        p=base.nvec(joint.get('StressBitmapPixelSize'))
        assert abs(p-.005).max()<1.e-12
        old=z.T@z/len(z)+np.diag(p*p)/12.
        d=fixed27(body,j)
        ratio=amount(j,delta)
        assert abs(d['A']*1.e-6-len(z)*area*ratio)<1e-11
        Ixx,Iyy,Ixy=d['I']
        if k<3:Ixy*=-1
        new=np.array([[Iyy,Ixy],[Ixy,Ixx]])/d['A']*1.e-6
        Q=morph.matq(joint.get('StressOrientation'))[:,:2]
        increment=Q@(new-old)@Q.T
        ids=[joint.get(v)for v in ('Body1ID','Body2ID')]
        pair=[cfg.find("BODY[@ID='"+i+"']")for i in ids]
        prior=KREF[j]/2.;ledger=prior*ratio
        assert prior==float(morph.K[5 if j==5 else 6])/2.
        total=sum(float(b.get('Mass'))for b in pair)
        for b in pair:
            m0=float(b.get('Mass'));newmass=m0+(ledger-prior)*m0/total
            portion=fraction*ledger*m0/total
            I0=reference.moments(b)
            I=I0*(newmass/m0)+portion*reference.cov2tensor(increment)
            eig=float(np.min(np.linalg.eigvalsh(reference.tensor2cov(I))))
            assert eig>0 and portion<=newmass
            b.set('MOI',ode.vec(morph.to_mom(I)))
            if delta:b.set('Mass',format(newmass,'.17e'))
            assert abs(reference.moments(b)-I).max()<1e-10
            rows.append(dict(shaft=name,piece=b.get('ID'),fraction=fraction,radial_kg=portion,
                     nominal_kg=ledger*m0/total,original_kg=m0,final_kg=newmass,area_mm2=d['A'],
                     rel_change=np.linalg.norm(I-I0)/np.linalg.norm(I0),min_eig=eig,
                     Ixx=I[0,0],Iyy=I[1,1],Izz=I[2,2],Ixy=I[0,1],Ixz=I[0,2],Iyz=I[1,2]))
    assert len(rows)==8 and abs(sum(x['nominal_kg']for x in rows)-293.)<1.e-7
    assert abs(sum(x['final_kg']-x['original_kg'] for x in rows))<1e-8
    return ode.to_bytes(tree),rows
def settings27():
    out=[]
    for block in range(1,9):
        seed=2707100+block
        for pos,x in enumerate(qmc.Sobol(len(COLUMNS),scramble=True,seed=seed).random_base2(1),1):
            for name,mu in [('P',.85),('Q',1.)]:
                c=f'{name}{2*(block-1)+pos:02d}'
                r=CENTER.copy();r[0]=mu
                v=r+np.array(list(base.SCALES.values()))*(2*x-1)
                out.append(dict(case=c,block=block,position=pos,seed=seed,extra=int(pos==1 and name==('P'if block%2 else'Q')),
                                **dict(zip(COLUMNS,v.tolist()))))
    return out
def create27():
    bind27()
    DATA27.mkdir(exist_ok=True,parents=True)
    rows=settings27();seeds={r['seed']for r in rows}
    assert len(rows)==32 and len(seeds)==8 and sum(r['extra']for r in rows)==8
    assert seeds.isdisjoint(r['seed']for r in settings())
    assert sha(OUT/'27_contours.json')=='dd0b32cb86c58802b41fa78bb66a6c006443395f6038487f82cee9c9ef0fde32'
    assert sha(OUT/'23_contours.json')=='63f3ffaae2c6cf5f53c9bf38ecaa69931317b1e41c2e9118db38649152131ae1'
    assert seeds.isdisjoint(r['seed']for r in settings25())
    jobs=[];inputs=[];tensors=[]
    a,_=base.corners()['S'];ode.lens0('4')
    for r in rows:
        with tempfile.TemporaryDirectory(dir=base.W,prefix='xml27_')as folder:
            raw,info=ode.build_xml(a,Path(folder),threshold=400.,**{key:r[key]for key in COLUMNS})
        same=shared(raw)
        for b in DESIGNS27:
            blob,changes=alter27(raw,b,r['tensor_fraction'])
            assert shared(blob)==same
            if b=='S15':assert blob==setup24.tensor_change(raw,b,r['tensor_fraction'])[0]
            for q in changes:tensors.append(dict(body=b,case=r['case'],**q))
            for us in (50,25)if r['extra']else(50,):
                arm='K' if us==50 else 'U'
                x=base.proc(blob,'K')
                if us==25:
                    x,n=re.subn(rb' IntegrationStepSize="[^"]+"',f' IntegrationStepSize="{us/1.e6:.17g}"'.encode(),x)
                    assert n==1
                stem=f"{arm}_{r['case']}_{b}"
                p=path27(stem)
                if p.exists():assert gzip.decompress(p.read_bytes())==x
                else:
                    p.parent.mkdir(exist_ok=True,parents=True)
                    p.write_bytes(gzip.compress(x,mtime=0))
                prop=base.inspect(x)
                assert abs(prop['muscle_volume']-3.412272089296229)<1.e-8
                inputs.append(dict(stem=stem,hash=dig(x),common=dig(shared(x)),**prop,**audit_initial(x)))
                for law in ('box','disk'):
                    binary=EXE/(law+'_local.exe')
                    jobs.append(dict(arm=arm,case=r['case'],body=b,us=us,law=law,stem=stem,
                                  group='duty',block=r['block'],position=r['position'],seed=r['seed'],source_sha=dig(x),
                                  binary=binary.relative_to(ROOT).as_posix(),exe_sha=sha(binary),trial=stem+'_'+law))
    assert len(jobs)==400
    jobs.sort(key=lambda j:(j['us']==25,j['block'],j['position'],j['case'],j['law'],j['body']))
    rec=dict(settings=rows,jobs=jobs,script=sha(__file__),generator=sha(map27.__file__),setup=sha(setup24.__file__),recorder=sha(motion24.__file__),
          policy=sha(HERE/'protocols/27b_holdout.md'),maps=sha(OUT/'27_contours.json'),source=sha(OUT/'23_contours.json'))
    f=DATA27/'lock.json'
    if f.exists():assert jread(f)==rec
    else:
        assert not (DATA27/'runs').exists()
        djson(f,rec)
    csvout(DATA27/'inputs.csv',inputs);csvout(DATA27/'inertia.csv',tensors);csvout(DATA27/'settings.csv',rows)
    print('Frozen',len(jobs),sha(f),flush=True)
def run27b(workers):
    bind27()
    t=time.perf_counter()
    rec=jread(DATA27/'lock.json')
    assert rec['script']==sha(__file__) and rec['recorder']==sha(motion24.__file__)
    jobs=rec['jobs'];rows=[];failure=[]
    new=sum(not (DATA27/'runs'/r['trial']/'meta.json').exists()for r in jobs)
    with Meter('27b_motion',1.)as meter,ThreadPoolExecutor(max_workers=workers)as pool:
        meter.stage='clearance_heldout'
        plan={pool.submit(job24,j,DATA27):j for j in jobs}
        for f in as_completed(plan):
            try:
                r=f.result();rows.append(r)
                if len(rows)%8==0:print(len(rows),'of',len(jobs),r['trial'],r['steps'],round(time.perf_counter()-t,2),flush=True)
                if len(rows)%32==0:csvout(DATA27/'checkpoint.csv',rows)
            except Exception as e:
                failure.append((plan[f]['trial'],str(e)));traceback.print_exc()
    if failure:
        djson(DATA27/'exceptions.json',failure);raise RuntimeError(failure)
    assert len(rows)==len(jobs)
    csvout(DATA27/'runs.csv',sorted(rows,key=lambda r:r['trial']))
    (DATA27/'checkpoint.csv').unlink(missing_ok=True)
    summary=dict(n=len(rows),new=new,workers=workers,elapsed=time.perf_counter()-t,
          steps=sum(int(r['steps'])for r in rows),complete=sum(r['complete']for r in rows),
          two=sum(r['two_seconds']for r in rows),comparable=sum(r['comparable']for r in rows),
          repairs=sum(r['repairs']for r in rows),unresolved=sum(not r['converged']for r in rows))
    djson(DATA27/'summary.json',summary)
    print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=22)
    p.add_argument('--setup',action='store_true');a=p.parse_args()
    if a.setup:create27()
    else:run27b(a.jobs)
