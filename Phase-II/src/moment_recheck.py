"""Portable reproduction entry point. Extract the complete kit. python -I -B moment_recheck.py"""
import sys,os,csv,hashlib,json,io,contextlib
from pathlib import Path
if sys.version_info<(3,11):raise RuntimeError('Requires Python 3.11+')
if not __debug__:raise RuntimeError('Remove -O. Assertions are part of the verification.')
here=Path(__file__).resolve().parent
manifest=json.loads((here/'manifest.json').read_text('utf-8'))
def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
for path,code in manifest['files'].items():
    if digest(here/path)!=code:raise ValueError('File differs from the archived run: '+path)
sys.path.insert(0,str(here))
import force_share as engine
from force_transfer import transfer,ladder
from hidden_sites import hidden
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as file:return list(csv.DictReader(file))
def pick(rows,**params):return [v for v in rows if all(v[k]==str(w) for k,w in params.items())]
def run(out):
    src=here/engine.FILE
    with contextlib.redirect_stdout(io.StringIO()):
        engine.task(src,out)
        transfer(src,read(here/'alternatives.csv'),out)
        ladder(src,out)
        boundary=hidden(src,out)
    for name,code in manifest['tables'].items():
        if digest(out/name)!=code:raise RuntimeError('Different result: '+name)
    limits=pick(read(out/'limits.csv'),mode='published',mm=25)
    singles=pick(limits,size=1)
    pairs=pick(limits,size=2)
    leaders=max(pairs,key=lambda v:float(v['limit_MPa']))
    assert len(limits)==191 and len(singles)==29 and len(pairs)==56 and leaders['key']=='W+Y'
    assert not any(int(v['at65']) for v in limits if int(v['size'])>=2)
    print('SHA-256 matches for %d result files.'%len(manifest['tables']))
    for t in [65,71]:
        allowed={v['key'] for v in singles if float(v['limit_MPa'])>t}
        n=sum(all(a in allowed for a in v['key'].split('+')) for v in pairs)
        print('25 mm | %d MPa | %d/29 above | %d/56 pairs separately above | 0/56 pairs jointly feasible'%(t,len(allowed),n))
        if t==65:assert n==23 and len(allowed)==17
    print('Highest bound at 25 mm | %s | %s | %.6f MPa'%(leaders['specimen'],leaders['positions'],float(leaders['limit_MPa'])))
    alt=pick(read(out/'projected.csv'),lever_cm=67,group='all',pressure=65)
    assert [int(y['feasible']) for y in alt]==[0,5,15]
    print('Alternative moments | posterior force x 67 cm | 0, 5, 15 of 15 BHI 3033 pairs')
    v=next(r for r in boundary if r['mode']=='scaled_label' and r['threshold']==65 and r['missing']==2)
    assert v['n']==16 and v['possible']==16 and 64.979<v['best_pooled_MPa']<64.981
    print('Unmeasured pair at observed minimum area | %.6f MPa (sensitivity only)'%v['best_pooled_MPa'])
    print('See',out)
if __name__=='__main__':
    out=Path(sys.argv[1]) if len(sys.argv)>1 else here/'audit'
    if out.exists() and any(out.iterdir()):raise FileExistsError('Give an empty directory for the new run, e.g. python -I -B moment_recheck.py audit2')
    run(out)
