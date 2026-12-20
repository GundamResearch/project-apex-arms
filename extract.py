"""Rebuild the complete paired table from original arrays. Requires NumPy."""
import hashlib, json, sys, csv, io, zipfile
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
def extract(read):
    plan=read('plan.json')
    assert sha(plan)=='38013f70ab580bd26010a6b390c1167d6b1c20bbd5488dde998d0a3c1868da39'
    t=json.loads(plan)
    files={}
    out=io.StringIO()
    w=csv.writer(out,lineterminator='\n')
    w.writerow('block food route guild setting cell rep seed on adults recruits sum_L sum_U'.split())
    cells=t['cells']
    for c in cells:
        if c['label']['branch']!='all':continue
        j=c['cell']
        for k in (j,j+1):
            d=cells[k]; tag=d['label']
            assert tag['branch']==('all' if k==j else 'noarm')
            assert {**tag,'branch':'all'}==c['label']
            v={**d['first'],'controls':dict(d['first']['controls'])}
            if k!=j:assert v['controls'].pop('contact')==0
            assert v=={**c['first'],'controls':dict(c['first']['controls'])}
            name=f'p{k//3:04d}'
            meta=json.loads(read(name+'.json'))
            raw=read(name+'.npz')
            assert meta['sha']==sha(raw) and meta['design']==sha(plan) and meta['steps']==264 and meta['rep']==128
            files[name]=meta['sha']
            offset=128*meta['cells'].index(k)
            with np.load(io.BytesIO(raw),allow_pickle=False) as z:
                a,b,u=z['adult'],z['derived'],z['terminal']
            for r in range(128):
                i=offset+r
                n=a[i,t['columns'].index('focal.n')]
                assert n==int(n)==b[i,0]
                w.writerow([tag['block'],tag['food'],tag['regime'],tag['guild'],j,k,r,v['seed']+r,int(k==j),int(n),int(u[i,:,0].sum()),float(a[i,t['columns'].index('focal.L')]),float(b[i,t['derived'].index('absolute_arm')])])
    return out.getvalue().encode(),files
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    with zipfile.ZipFile(sys.argv[1]) as z:data,files=extract(z.read)
    assert data==(HERE/'records.csv').read_bytes()
    print('PASS',len(files),'arrays;',len(data.splitlines())-1,'rows reproduced exactly')
