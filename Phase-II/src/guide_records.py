"""Static, offline site records. Generated only from released data."""
from io_apex import *
import numpy as np,pandas as pd
import gzip,base64,pymupdf
R=OUT/'release'
S=R/'synthesis'
D=ROOT/'guide'
def convert(x):return json.loads(x.to_json(orient='records',double_precision=13))
def run():
    D.mkdir(exist_ok=True)
    a=pd.read_csv(S/'profiles.csv');t=pd.read_csv(S/'trajectories.csv');b=pd.read_csv(S/'regions.csv')
    past=['update','focal.n','focal.kg_body','focal.L','focal.learn','rival.n','grazer.n','browser.n']
    z=pd.read_csv(S/'community.csv').query("branch=='all'")
    assert len(a)==128 and int((a.recruits>0).sum())==126 and len(z)==72 and len(t)==len(b)==1024
    h=z.sort_values('focal.L')
    assert h['focal.L'].max()<1 and (h.absolute>1).sum()==36 and h.joint.sum()==82
    arr=np.frombuffer(gzip.decompress((R/'choice/flags.bin.gz').read_bytes()),'u1').reshape(450,6,41,77)
    deck=np.unpackbits(arr[202],axis=-1,bitorder='little')[...,:609].transpose(2,0,1)
    assert deck.sum()==20551
    shots=np.packbits(deck,bitorder='little')
    files=['00_AfterTheBoundary','00_APEX_CN','01_Replacement','02_OneReading','03_OneMoment','04_OneBit','05_ArmContact']
    books=[]
    for k in files:
        f=ROOT/'output/pdf'/(k+'.pdf')
        pdf=pymupdf.open(f)
        books.append(dict(key=k,pages=len(pdf),name=pdf.metadata['title'],size=f.stat().st_size,hash=sha(f)))
        pdf.close()
    src=[S/(w+'.csv') for w in ('profiles','trajectories','regions','community')]+[R/'choice/flags.bin.gz',R/'portraits/examples.csv']
    out=dict(runs=convert(a),path=json.loads(t[past].to_json(orient='values',double_precision=10)),
       region_names=b.region.iloc[:8].tolist(),regions=b[['focal','rival','grazer','browser']].values.tolist(),books=books,
       order=past,commands=base64.b64encode(shots.tobytes()).decode(),panels=convert(h),sources={p.relative_to(ROOT).as_posix():sha(p) for p in src})
    assert all(z.rep==i for i,z in a.iterrows())
    assert all(np.array_equal(q.rep.values,np.repeat(np.arange(128),8)) for q in (t,b))
    assert np.array_equal(b.focal.values.reshape(-1,8).sum(1),a.recruits)
    (D/'evidence.js').write_text('window.APEX_EVIDENCE='+json.dumps(out,separators=(',',':'),ensure_ascii=False,allow_nan=False)+';\n',encoding='utf8')
    print('checked',len(books),'books',len(t),'time samples',int(deck.sum()),'passes')
if __name__=='__main__':run()
