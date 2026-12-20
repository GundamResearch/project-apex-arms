"""CK. Byte-pinned public supplementary tables and a standalone statistical summary."""
from io_apex import *
import pandas as pd,numpy as np
from numpy import quantile as quant
from itertools import product
import sys
PUBLIC='https://static-content.springer.com/esm/art%3A10.1038%2Fnature25479/MediaObjects/41586_2018_BFnature25479_MOESM'
PIN={'stride':(4,4953099,'5c9902846122d77254419b48da44b63c3dece742a46dbf382be5fde5a45de35b'),
     'muscle':(3,24406,'035f2f2c4d4fe6b6a58322df2eb854abf33f174890efa20d8811ace5fa5b88b1')}
CK=OUT/'behaviour'/'stride'
LOCAL=INPUT/'links'/'stride'
ANIMALS=['cheetah','impala','lion','zebra']
def raw(key):
    return LOCAL/('wilson_'+key+'.csv')
def locate(key,allow=False):
    num,size,digest=PIN[key];f=raw(key)
    if not f.exists() and allow:
        url=PUBLIC+str(num)+'_ESM.csv'
        import requests
        with requests.get(url,stream=True,timeout=(20,45)) as r:
            r.raise_for_status()
            v=bytearray()
            for b in r.iter_content(32768):
                v.extend(b)
                if len(v)>size:raise ValueError('unexpected release size')
        if len(v)!=size or hashlib.sha256(v).hexdigest()!=digest:raise ValueError('source may have changed')
        f.parent.mkdir(exist_ok=True,parents=True)
        with f.open('xb') as fp:fp.write(v)
    if not f.is_file():raise FileNotFoundError('For the optional CK comparison use python src/stride_source.py --download')
    assert f.stat().st_size==size and sha(f)==digest
    return f
def read_strides():
    x=pd.read_csv(locate('stride'))
    assert x.shape==(46429,10) and x.groupby('species').ID.nunique().sum()==29
    assert np.isfinite(x.iloc[:,1:].to_numpy()).all()
    assert (x.speed>0).all() and (x.centrip_acc>=0).all()
    return x
def table(x):
    # Performance targets from Extended Data Table 2b. Signed components are separated.
    known=[[19.9,12.3,8.3,-10.6,33.3,-39,109,-114],[13.8,10.9,5.7,-6.3,22.1,-24,59,-60],
       [13.9,6.5,5.2,-7.,20.5,-24,48,-56],[10.6,5.6,3.9,-3.8,9.9,-9,24,-22]]
    entries=[];details=[]
    for species,targets in zip(ANIMALS,known):
        y=x[x.species==species]
        fields=[('speed',1),('centrip_acc',1)]+list(product(['tang_acc','work','power'],[1,-1]))
        for j,((var,s),ref) in enumerate(zip(fields,targets)):
            vec=y[var].to_numpy()*s
            vec=vec[vec>0]
            # Every speed positive. Only signed variables are split conditionally.
            if var=='centrip_acc':vec=y[var].to_numpy()
            digits=1 if j<5 else 0
            row=dict(species=species,measure=var,sign=s,n=len(vec),published=ref,places=digits)
            for m in ['hazen','linear','weibull','higher','inverted_cdf']:
                row[m]=s*quant(vec,.98,method=m)
                row[m+'_match']=int(round(row[m],digits)==ref)
            assert row['hazen_match']
            entries.append(row)
        for ind,b in y.groupby('ID'):
            acc=np.hypot(b.tang_acc,b.centrip_acc)
            radius=b.centrip_acc*b.ef_radius-b.speed**2
            details.append(dict(species=species,individual=ind,strides=len(b),peak=b.speed.max(),
                speed98=quant(b.speed,.98,method='hazen'),acc98=quant(acc,.98,method='hazen'),
                min_acc=acc.min(),max_acc=acc.max(),radius_error=abs(radius).max(),
                min_speed=b.speed.min(),median_speed=b.speed.median(),max_heading=b.heading.max()))
    dump(CK/'table2b.csv',entries);dump(CK/'individuals.csv',details)
    return entries
def muscle():
    x=pd.read_csv(locate('muscle'),encoding='latin1')
    assert x.iloc[0]['Max power.1']=='W/kg'
    x=x.iloc[1:].copy()
    x['power']=x['Max power.1'].astype(float)
    x['volume_power']=x['Max power'].astype(float)
    assert len(x)==174 and x.groupby('Animal').Individual.nunique().sum()==27
    rows=[]
    for name,y in x.groupby('Animal'):
        avg=y.groupby('Individual').power.mean()
        rows.append(dict(species=name.lower(),fibres=len(y),animals=len(avg),equal_fibre=y.power.mean(),
            equal_animal=avg.mean(),between_animal_sd=avg.std(),min_animal=avg.min(),max_animal=avg.max(),
            density_ratio=(y.volume_power/y.power).mean()))
    dump(CK/'muscle.csv',rows)
def run_ck(allow=False):
    CK.mkdir(exist_ok=True,parents=True)
    notes=[]
    for k,(i,n,d) in PIN.items():
        f=locate(k,allow)
        notes.append(dict(file=f.name,url=PUBLIC+str(i)+'_ESM.csv',bytes=n,sha256=d,
                          source='Wilson et al. Nature 554 (2018)',doi='10.1038/nature25479',accessed='2026-12-20 UTC'))
    dump(INPUT/'links'/'wilson_sources.csv',notes)
    x=read_strides()
    rows=table(x)
    muscle()
    count={k:sum(a[k] for a in rows) for k in rows[0] if k.endswith('_match')}
    print(count)
    put(CK/'source.json',dict(rows=len(x),subjects=29,targets=len(rows),fibres=174,muscle_subjects=27,**count))
if __name__=='__main__':run_ck('--download' in sys.argv)
