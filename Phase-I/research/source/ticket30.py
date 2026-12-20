from maketicket23 import propose
import gzip,json
from shape21 import *
import proof30 as test
def make():
    spec,new,D,s1,s2=test.inputs()
    v=dict(reference=s1,candidate=s2,ratio=test.RATIO,triples={})
    for k,ref,target,m in test.tests(spec,new,D):
        v['triples'][k]=propose(ref,target)
        print(k,m,flush=True)
    blob=json.dumps(v,separators=(',',':'),sort_keys=True).encode('ascii')
    (OUT/'31_witnesses.json.gz').write_bytes(gzip.compress(blob,mtime=0))
    csvout('31_certificates.csv',test.verify())
if __name__=='__main__':make()
