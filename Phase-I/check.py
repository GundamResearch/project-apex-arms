import csv, hashlib, json, zipfile, sys
from pathlib import Path
root = Path(__file__).resolve().parent / 'results'
with (root/'qualification.csv').open(encoding='utf-8-sig') as f:
    runs = {r['run']:r for r in csv.DictReader(f)}
s = json.loads((root/'screen.json').read_bytes())
assert len(runs)==12
for key, field in [('n','n_proposed'),('n_valid','valid'),('n_strict','strict'),('n_selected','n_stage2')]:
    total=sum(int(r[key]) for r in runs.values())
    assert total==s[field]
    print(field,total)
for arg in sys.argv[1:]:
    p=Path(arg)
    code=p.stem.removeprefix('Search-')
    ref=root/'search'/code/'run.json'
    with zipfile.ZipFile(p) as z:
        prefix='results/search/'+code+'/'
        meta=z.read(prefix+'run.json')
        assert meta==ref.read_bytes()
        j=json.loads(meta)
        assert j['code']==code and len(j['rows'])==16
        assert j['batch']*len(j['rows'])==int(runs[code]['n'])
        for i,row in enumerate(j['rows']):
            assert row['gen']==i
            assert hashlib.sha256(z.read(prefix+'g%02d.npz'%i)).hexdigest()==row['sha256']
    print(code,'batch digests OK')
