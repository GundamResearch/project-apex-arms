"""Export the audited per-treatment sums without using a server or remote requests."""
from io_apex import *
import gzip,math,collections
Z=OUT/'release/arm_audit'
def make():
    data={}
    assert sha(Z/'sums.csv.gz')==get(Z/'source.json')['sums']
    with gzip.open(Z/'sums.csv.gz','rt',encoding='utf8') as fp:
        for r in csv.DictReader(fp):
            j=int(r['setting']);k=int(r['rep']);seed=int(r['seed'])
            x=data.setdefault(j,dict(cell=j,food=r['food'],regime=r['regime'],rows={}))
            pair=x['rows'].setdefault(k,[k,seed,None,None])
            assert pair[1]==seed
            pair[2 if int(r['contact']) else 3]=[int(float(r['n'])),int(r['end']),float(r['kg_body']),float(r['L']),float(r['absolute'])]
    entries=[]
    for j,x in sorted(data.items()):
        x['rows']=[v for _,v in sorted(x['rows'].items())];entries.append(x)
        assert len(x['rows'])==128
        assert all(t[2] and t[3] for t in x['rows'])
    raw=dict(groups=entries,sha=sha(Z/'sums.csv.gz'),limits=[math.exp(-.65),math.exp(.84),math.exp(-.65-1.61/3),math.exp(.84+.75/3)])
    (ROOT/'guide/pairs-data.js').write_text('window.APEX_PAIRS='+json.dumps(raw,separators=(',',':'),ensure_ascii=False,allow_nan=False)+';\n',encoding='utf8')
    print(len(entries),len(entries)*128,raw['sha'])
if __name__=='__main__':make()
