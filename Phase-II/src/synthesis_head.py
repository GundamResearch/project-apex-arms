"""Close the six finished median-position cells, retaining multiplicity for the full original design."""
import skull_score as s
import pandas as pd,numpy as np
from io_apex import *
def check():
    dest=OUT/'release/head'
    dest.mkdir(parents=True,exist_ok=True)
    nat={};effects=[];pop=[];effort=[];direct=[]
    for key,d in s.plans('core'):
        if not key.endswith('_median'):continue
        a,b,c,f,g=s.assemble('core',key,d,save=True)
        assert c['attempts']==2048 and c['transfers']==65536
        assert all(r['family']==378 for r in a)
        print(key,c['eligible'],f['last'],f['mass_kg'],f['head'],f['L'],flush=True)
        nat[key]=g;effects.extend(a);direct.extend(b);effort.append(c);pop.append(f)
    assert len(nat)==6
    delta=s.within(nat)
    assert len(delta)==25 and all(v['family']==85 for v in delta)
    put(dest/'effort.json',effort)
    for key,data in [('shapley',effects),('direct',direct),('natural',pop),('paired',delta)]:dump(dest/(key+'.csv'),data)
    print(pd.DataFrame(effects).query("measure=='present'").pivot(index='panel',columns='test',values='estimate').round(5).to_string())
    print('Complete median subset only. Other site models and stresses not counted.')
if __name__=='__main__':check()
