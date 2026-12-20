"""Extract a short diagnostic from 24 slices in the frozen BK arrays. No simulation."""
from io_apex import *
import numpy as np,io,gzip,zipfile,collections,math
BASE=OUT/'ecosystem/worlds/branches'
A=OUT/'release/arm_audit'
def main():
    plan=get(BASE/'plan.json')
    assert plan['rep']==128 and plan['derived'][1]=='absolute_arm'
    obj={}
    with zipfile.ZipFile(ROOT/'reproduction/00F_Directions.zip') as z:
        for name,ref in [('adults',True),('switches',False)]:
            with io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(z.read(name+'.csv.gz'))),encoding='utf8') as p:
                for row in csv.DictReader(p):
                    if (ref and row['guild']=='HR') or (not ref and row['branch']=='noarm'):
                        obj[int(row['cell']),int(row['rep'])]=row
    assert len(obj)==3072
    nd=[];chain=[];n=0;err=0.
    for c,state in enumerate(plan['cells']):
        m=state['label']
        if m['guild']!='HR' or m['branch'] not in ('all','noarm'):continue
        ref=m['branch']=='all'
        origin=c if ref else c-1
        assert origin==m['block']*85+77
        a=state['first'];b=plan['cells'][origin]['first']
        assert b['seed']==a['seed'] and a['prey'] and a['competitor']=='evolving'
        if not ref:
            assert {k:v for k,v in a.items() if k!='controls'}=={k:v for k,v in b.items() if k!='controls'}
            assert dict(a['controls'])==dict(b['controls'],contact=0.)
        f=BASE/('p%04d.npz'%(c//3))
        meta=get(f.with_suffix('.json'));assert sha(f)==meta['sha'] and c==meta['cells'][c%3]
        offset=128*(c%3);slice_=slice(offset,offset+128)
        with np.load(f,allow_pickle=False) as z:
            frames=z['adult'][slice_];d=z['derived'][slice_];end=z['terminal'][slice_,:,0].sum(axis=1)
        assert np.isfinite(d[:,:2]).all()
        indices={k:plan['columns'].index('focal.'+k) for k in ('n','mass','arm','kg_body','L')}
        chain.append(dict(cell=c,source=f.relative_to(ROOT).as_posix(),sha256=meta['sha'],first=offset,rows=128))
        for r in range(128):
            k=obj[c,r];assert int(k['seed'])==a['seed']+r and int(k['end'])==int(end[r])
            v={j:float(frames[r,i]) for j,i in indices.items()}
            v['absolute']=float(d[r,1])
            assert v['n']==d[r,0]
            for j,value in v.items():
                if j not in k:continue
                y=float(k[j])
                e=abs(value-y)/max(1.,abs(y))
                err=max(e,err);n+=1
                assert e<1.e-13,(c,r,j,value,y)
            nd.append(dict(setting=origin,cell=c,rep=r,seed=a['seed']+r,contact=int(ref),food=m['food'],regime=m['regime'],end=int(end[r]),**v))
    assert len(nd)==3072 and len(chain)==24
    A.mkdir(exist_ok=True,parents=True)
    dump(A/'slices.csv',chain)
    s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(nd[0]),lineterminator='\n')
    w.writeheader();w.writerows(nd)
    (A/'sums.csv.gz').write_bytes(gzip.compress(s.getvalue().encode('utf8'),mtime=0))
    put(A/'source.json',dict(plan=sha(BASE/'plan.json'),slices=sha(A/'slices.csv'),sums=sha(A/'sums.csv.gz'),
        definition=sha(ROOT/'docs/Arm_check.md'),shared_records=len(nd),shared_fields_tested=n,max_scaled=err,prior_kit=sha(ROOT/'reproduction/00F_Directions.zip')))
    print(get(A/'source.json'))
if __name__=='__main__':main()
