from gallery_dyad import CG,DATA
from io_apex import put,get,sha
import numpy as np,json,subprocess
doc=json.loads((DATA/'archive.js').read_text(encoding='utf-8').split('=',1)[1].strip().rstrip(';'))
ids=[r['id'] for w in doc['runs'].values() for r in w['records']]
def read(id):
    f=CG/(id+'.npz')
    assert get(f.with_suffix('.json'))['sha']==sha(f)
    with np.load(f) as z:return z['expected']
x=np.stack([read(r) for r in ids]).astype('<f8')
run=subprocess.run(['node','src/lab_decision_check.cjs'],input=x.tobytes(),stdout=subprocess.PIPE,check=True)
res=json.loads(run.stdout)
put(CG/'client.json',res)
print(res)
