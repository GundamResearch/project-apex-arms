"""Precommitted matched controller selection and transfer. F12 and T13 use different perturbations."""
from plan12 import *
from plan12 import OUT as F12
from control_patch import apply,LIM,GROUPS,DIM
import argparse,collections
T=RES/'transfer13'
POLICY=ROOT/'docs/Transfer13.md'
def perturb(seed,n,block):
    for i,v in enumerate(qmc.Sobol(7,scramble=True,seed=seed).random_base2(n)):
        for p,mu in [('P',.85),('Q',1.)]:
            yield dict(case=f'{p}{(block-1)*2**n+i+1:02d}',block=block,position=i+1,seed=seed,
               **{k:(mu if k=='traction'else C[k])+SCALES[k]*(2*float(x)-1.)for k,x in zip(C,v)})
def environments():
    return {'pilot':[dict(case=p+'00',block=0,position=0,seed=0,**{**C,'traction':mu})for p,mu in [('P',.85),('Q',1.)]],
        'choose':list(perturb(1308320,2,1)),
        'test':[q for j in range(1,9)for q in perturb(1308400+j,2,j)]}
def controls():
    x=np.vstack([np.zeros(DIM)]+[(2*qmc.Sobol(DIM,scramble=True,seed=1308301+i).random_base2(5)-1.)*f*LIM for i,f in enumerate([.125,.25,.5,1.])])
    assert x.shape==(129,11) and len(np.unique(x,axis=0))==129
    return x
def digest(b):return hashlib.sha256(b).hexdigest()
def register():
    T.mkdir(exist_ok=True,parents=True);x=controls()
    inputs=environments();front=readj(F12/'protocol.json')
    assert front['cells']==corners() and not set(front['seeds']).intersection({q['seed']for q in inputs['test']})
    assert len({tuple(q[k] for k in C)for rows in inputs.values()for q in rows})==74
    table(T/'pulses.csv',[dict(index=i,**{'x'+str(k):a for k,a in enumerate(row)})for i,row in enumerate(x)])
    table(T/'conditions.csv',[dict(stage=g,**c)for g,r in inputs.items()for c in r])
    files=[POLICY,Path(__file__),Path(__file__).with_name('tune13.py'),ROOT/'src/control_patch.py',ROOT/'src/ode.py',ROOT/'src/extension/plan12.py']
    obj=dict(parent=sha(F12/'protocol.json'),files={p.name:sha(p)for p in files},arms=list(CELLS),cells=front['cells'],
        seeds=[1308301,1308302,1308303,1308304,1308320,*range(1308401,1308409)],settings=inputs,bank=sha(T/'pulses.csv'),groups=GROUPS,
        dimensions=DIM,bounds=LIM,solver=front['solvers'],budgets=dict(pilot=2064,choose=1536,test=2560,half=256,free=256))
    file=T/'protocol.json'
    if file.exists():assert json.loads(json.dumps(obj,default=pyval))==readj(file)
    else:writej(file,obj);checkpoint('transfer13_lock',sha=sha(file),n_upper=6672)
    return obj
def generate():
    t=time.perf_counter();d=register();ode.lens0('4');rows=[]
    for step,conditions in d['settings'].items():
        for c in conditions:
            for b,(a,opts)in d['cells'].items():
                env={**opts,**{k:c[k]for k in C}}
                with tempfile.TemporaryDirectory(dir=W,prefix='pulse13_')as tmp:
                    raw,info=ode.build_xml(a,Path(tmp),threshold=400.,**env)
                    tree=ET.ElementTree(ET.fromstring(raw))
                    assert ode.to_bytes(tree)==raw
                    if step=='pilot':
                        drive=controls()[7]
                        test,inp=ode.build_xml(a,Path(tmp),threshold=400.,drive=drive,**env)
                        apply(tree,drive);assert ode.to_bytes(tree)==test,(step,b)
                out=T/'base'/step/(c['case']+'_'+b);out.mkdir(parents=True,exist_ok=True)
                (out/'configuration.xml.gz').write_bytes(gzip.compress(raw,compresslevel=4,mtime=0))
                rows.append(dict(stage=step,case=c['case'],cell=b,sha256=digest(raw),**inspect(raw)))
    assert len(rows)==296
    table(T/'base.csv',rows)
    checkpoint('transfer13_base',n=len(rows),sha=sha(T/'base.csv'));print('Base',len(rows),time.perf_counter()-t,flush=True)
def material(stage,case,cell,i,tag):
    from foot_nodes import FREE
    src=T/'base'/stage/(case+'_'+cell)
    blob=gzip.decompress((src/'configuration.xml.gz').read_bytes())
    if i:
        tree=ET.ElementTree(ET.fromstring(blob));apply(tree,controls_bank[i]);blob=ode.to_bytes(tree)
    if tag in ['H','K']:blob=proc(blob,tag)
    if tag=='F':
        blob,n=FREE.subn(b'',blob)
        assert n==1 and b'TrunkFloatingHinge' not in blob and blob.count(b'<JOINT ')==20
    return blob
controls_bank=controls()
if __name__=='__main__':generate()
