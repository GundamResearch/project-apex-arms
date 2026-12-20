"""Portable checks of the exclusion pairs, with no application imports."""
from negative import Disk,perf_counter
from model import HERE,DATA,Rig,os,sys,json,Path,ctx
NEGATIVE=[
 ('unspaced','30','80','0','1'),
 ('extreme','30','80','10','1.025'),
 ('cross1','30','75','10','1.025'),
 ('cross2','67','80','10','1.025'),
 ('out3','30','74.375','10','1.025'),
 ('in2','67.25','80','10','1.025'),
 ('pivot1','62.375','79.25','10','1.025'),
 ('threeA','30','75.5','9.5','1.025'),
 ('threeB','63.5','80','9.5','1.025'),
 ('wall1','68','80','10.1','1.025'),
 ('forceC','30','75.75','10','1.001'),
 ('forceD','63.75','80','10','1.001'),
 ('forceE','30','80','10','1.001')]
DEST=Path(os.environ.get('APEX_REVIEW',HERE/'replay'))
def store(name,data):
    DEST.mkdir(exist_ok=True,parents=True)
    temp=DEST/(name+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+'\n',encoding='utf-8')
    temp.replace(DEST/(name+'.json'))
def exclusion(names=None):
    t=perf_counter();r=Rig()
    n=int(os.getenv('APEX_SUBSET','16'))
    points=r.subset(n)
    print('Verified candidate list',len(points),'out of',len(r.vertices),flush=True)
    out=[]
    for title,*k in NEGATIVE:
        if names and title not in names:continue
        q=Disk(r,points,*k).search()
        print(title,q['nodes'],q['depth'],q['unresolved'][:1],q['area'],round(q['seconds'],2),flush=True)
        out.append(dict(test=title,**q))
    store('disc_'+str(ctx.prec),dict(seconds=perf_counter()-t,precision=ctx.prec,grid=n,tests=out))
    assert out and all(not q['unresolved'] and not q['pending'] and q['area']=='1' for q in out)
    print('Verified all',len(out),'exclusions.',flush=True)
if __name__=='__main__':exclusion(sys.argv[1:])
