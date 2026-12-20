"""Prepare two separate fixed designs for the absolute crossing question.
T25 = 1.20 cap for both regions. R25 = 1.35 for the thigh, 1.20 for the shank.
The altered thigh cap is an explicit change of the original space budget.
"""
from sweep25 import *
from freeze23 import *
from maketicket23 import propose
import proof25
import gzip
def build25():
    rows=[];d={}
    for j in REGIONS:
        for name in ('T25','R25'):
            cap=1.35 if j==5 and name=='R25'else 1.20
            uid=best25(j,cap)['id']
            sec=use25(j,cap)
            rec,t=mapping(sec,j,320,n=1024,sample=16384)
            key=name+'_'+REGIONS[j];d[key]=rec
            a=tofield(rec,8192)
            geo=audit(a['sec'])
            gap=math.inf;support=0.;gross=0.
            for pair in a['sec']:
                q=pair[0];origin=q.c[len(q.c)//2]
                u=q.grid(16384,0)[0];theta=np.angle(u-origin)
                pp=rawpoints(j)-origin
                rr=np.interp(np.angle(pp),theta,abs(u-origin),period=2*np.pi)
                assert np.min(abs(pp)-rr)>1.
                bound=sum(abs(q.c*q.k))*np.pi/len(u)
                gap=min(gap,cKDTree(xy(u)).query(xy(pp+origin))[0].min()-bound)
                support=max(support,(xy(u)@envelope(j).T).max())
                gross+=q.geometry()[0]
            ref=sum(polygon(s[0])[0]for s in outlines('S',j))
            assert t['displacement']<.01 and gap>1. and support<cap and geo['radius_min_mm']>10. and geo['min_wall_mm']>15.
            if j==3:assert geo['gap_mm']>5.
            rows.append(dict(section=key,uid=uid,cap=cap,guard=gap,support=support,gross_area=gross,gross_vs_native=gross/ref,
                      J=a['J'],match_mm=t['displacement'],**geo))
            print(key,uid,'guard %.4f, support %.4f, gross %.4f'%(gap,support,gross/ref),flush=True)
    assert d['T25_shank']==d['R25_shank']
    obj=dict(format='APEX Laurent annulus / v1',scale=SCALE,coordinates='mm',sections=d)
    dst=OUT/'25_contours.json'
    if dst.exists():assert jread(dst)==obj
    else:djson(dst,obj)
    print('maps',sha(dst),flush=True)
    csvout('25_maps.csv',rows)
def make25():
    spec,new,D,s1,s2=proof25.inputs()
    v=dict(reference=s1,candidate=s2,ratio=proof25.RATIO,triples={})
    for k,ref,target,m in proof25.tests(spec,new,D):
        v['triples'][k]=propose(ref,target)
        print(k,m,flush=True)
    blob=json.dumps(v,separators=(',',':'),sort_keys=True).encode('ascii')
    (OUT/'25_witnesses.json.gz').write_bytes(gzip.compress(blob,mtime=0))
    csvout('25_certificates.csv',proof25.verify())
@lru_cache(None)
def fixed25(b,j,n=4096):
    if b not in ('T25','R25'):return fixed(b,j,n)
    return tofield(jread('25_contours.json')['sections'][b+'_'+REGIONS[j]],n)
if __name__=='__main__':build25();make25()
