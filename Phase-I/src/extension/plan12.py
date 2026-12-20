"""Freeze and instantiate the previously selected 2 by 2 leg interventions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
import gzip,tempfile,subprocess,re,itertools,shutil,xml.etree.ElementTree as ET
from scipy.stats import qmc
import ode,reference
OUT=RES/'factor12'
SPEC=ROOT/'docs/Factorial12.md'
EXE=ROOT/'build/factor12'
SEEDS=list(range(1207101,1207109))
C={'traction':.85,'strength':1.,'clock_factor':1.,'soil':1.,'grade':0.,'crossgrade':0.,'tensor_fraction':.5}
SCALES=dict(zip(C,[.025,.005,.002,.02,.005,.005,.25]))
LAWS=['box','disk'];AXES=['published','local'];CELLS='SGAR';ARMS='NMHK'
def trials():
    for i,seed in enumerate(SEEDS):
        for j,v in enumerate(qmc.Sobol(7,scramble=True,seed=seed).random_base2(3)):
            for d,mu in [('P',.85),('Q',1.)]:
                yield dict(case=f'{d}{i*8+j+1:02d}',block=i+1,position=j+1,seed=seed,
                    **{k:(mu if k=='traction' else C[k])+SCALES[k]*(2*float(x)-1) for k,x in zip(C,v)})
def corners():
    p=readj(RES/'joint_check/protocol.json')['subjects']
    s,base=p['Stan-H0'];r,new=p['RC3B-T2']
    return {'S':[s,base],'G':[s[:27]+r[27:],new],'A':[r[:27]+s[27:],base],'R':[r,new]}
def proc(xml,arm):
    if arm=='N':return xml
    if arm in 'HK':
        if arm=='K':
            assert xml.count(b' ERP="0.2"')==xml.count(b' CFM="1e-10"')==1
            xml=xml.replace(b' ERP="0.2"',b' SpringConstant="20000000000000"').replace(b' CFM="1e-10"',b' DampingConstant="8000000000"')
        xml,n=re.subn(rb' IntegrationStepSize="[^"]+"',f' IntegrationStepSize="{50/1e6:.17g}"'.encode(),xml)
        assert n==1
        return xml
    assert arm=='M'
    from foot_nodes import PAT,geom,setvalue
    assert len(PAT.findall(xml))==24
    for side in ('Left','Right'):
        d={geom(o)['ID']:o for o in PAT.findall(xml)}
        a,b=[d[side+'FootDigit4Contact'+str(i)]for i in [1,2]]
        p,q=geom(a),geom(b);assert p.pop('ID')!=q.pop('ID') and p==q
        out=a
        for k in ('SpringConstant','DampingConstant'):out=setvalue(out,k,format(float(p[k])*2,'.17g'))
        xml=xml.replace(a,out).replace(b,b'')
    assert len(PAT.findall(xml))==22
    return xml
def inspect(xml):
    x=ET.fromstring(xml)
    mass=sum(float(j.get('Mass'))for j in x.findall('BODY'))
    assert abs(mass-7206.495718438044)<1e-7
    muscles=x.findall('MUSCLE')
    vol=sum(float(j.get('PCA'))*float(j.get('FibreLength'))for j in muscles)
    com=sum(float(j.get('Mass'))*nvec(j.get('Position').replace('World ',''))for j in x.findall('BODY'))/mass
    stat={}
    for j in x.findall("JOINT[@Type='Fixed']"):
        X,da,_=reference.bitmap(j)
        stat[j.get('ID')]=len(X)*da
    assert len(stat)==6
    return dict(mass=mass,muscle_volume=vol,com_x=com[0],com_y=com[1],com_z=com[2],**stat)
def spec():
    cf=OUT/'protocol.json'
    cases=list(trials());cells=corners()
    for x in (RES/'joint_check/cases.csv',RES/'tc_holdout/cases.csv'):
        if x.is_file():assert not set(SEEDS).intersection(int(r['seed'])for r in readtab(x))
    exe={g+'_'+a:sha(EXE/(g+'_'+a+'.exe')) for g,a in itertools.product(LAWS,AXES)}
    obj=dict(policy=sha(SPEC),design=sha(Path(__file__)),controls=sha(RES/'joint_check/protocol.json'),cases=cases,cells=cells,seeds=SEEDS,solvers=exe,n=2048,sensitivity=768)
    if cf.exists():assert obj==readj(cf)
    else:writej(cf,obj);checkpoint('factor12_lock',sha=sha(cf),n=2816)
    table(OUT/'cases.csv',cases)
    return obj
def generate():
    obj=spec();ode.lens0('4')
    old=readtab(RES/'joint_check/cases.csv')[0]
    rows=[]
    for body,(a,opts)in obj['cells'].items():
        if body not in 'SR':continue
        with tempfile.TemporaryDirectory(dir=W,prefix='fx12_')as tmp:
            raw,info=ode.build_xml(a,Path(tmp),threshold=400.,**{**opts,**{k:float(old[k])for k in C}})
        name=('Stan-H0'if body=='S'else'RC3B-T2')+'_'+old['case']+'_box_local'
        assert raw==gzip.decompress((RES/'joint_check/ode'/name/'configuration.xml.gz').read_bytes()),body
    for case in obj['cases']:
        c=case['case'];eligible=c[0]=='P'and case['position']<=4
        data={}
        for body,(a,opts)in obj['cells'].items():
            with tempfile.TemporaryDirectory(dir=W,prefix='fx12_')as tmp:
                raw,info=ode.build_xml(a,Path(tmp),threshold=400.,**{**opts,**{k:case[k]for k in C}})
            data[body]=inspect(raw)
            for arm in ARMS if eligible and body in 'SR'else'N':
                xml=proc(raw,arm);folder=OUT/'inputs'/f'{arm}_{c}_{body}';folder.mkdir(parents=True,exist_ok=True)
                (folder/'configuration.xml.gz').write_bytes(gzip.compress(xml,compresslevel=4,mtime=0))
                writej(folder/'physical.json',info)
                rows.append(dict(arm=arm,case=c,body=body,sha256=hashlib.sha256(xml).hexdigest(),**data[body]))
        for b1,b2 in ['SG','AR']:
            assert max(abs(v-data[b2][k])for k,v in data[b1].items())<1e-10
    assert len(rows)==704
    table(OUT/'inputs.csv',rows)
    checkpoint('factor12_inputs',sha=sha(OUT/'inputs.csv'),n=len(rows))
    print(len(rows),'configurations',sha(OUT/'protocol.json'))
if __name__=='__main__':generate()
