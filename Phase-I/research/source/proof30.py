"""An additional claim, with relaxed space allowance for the thigh.
Run python -S proof30.py. Shares arithmetic and geometry with proof23.
"""
import proof23 as p
import gzip,json,hashlib,time
UNIT=1000
BETA=1002
GRID=8192
RATIO={'thigh':1001,'shank':1160}
def inputs():
    a=p.default_file();b=a.with_name('31_contours.json')
    spec,D,s1=p.read_contours(a);new,D2,s2=p.read_contours(b)
    assert D==D2
    return spec,new,D,s1,s2
def tests(spec,new,D):
    for region in ('thigh','shank'):
        id0='H30_'+region
        ck=new[id0]
        assert ck['areas']==([22050]if region=='thigh'else[15900,6725])
        grid,beta=(GRID,BETA) if region=='thigh'else (2*GRID,1010)
        m=p.model(ck,D,True,grid)
        points,pads=p.controls(m,region,RATIO[region],UNIT,beta,grid)
        pad=max(pads);slack=p.check_error(pad,beta,UNIT)
        for b in ('S5','S15'):
            id1=b+'_'+region
            assert ck['areas']==spec[id1]['areas']
            ref=p.reference(p.model(spec[id1],D))
            yield id1,ref,p.corners()+points,dict(section=region,base=b,ratio1000=RATIO[region],
                        segments=len(points)//3,ref_stations=len(ref),triangles=len(points)+4,
                        interpolation_pad_nano=p.ceildiv(pad*10**9,p.ONE),
                        slack_nano=slack*10**9//(p.SNAP*p.ONE*beta))
def verify():
    t=time.perf_counter()
    spec,new,D,s1,s2=inputs()
    obj=json.loads(gzip.decompress(p.default_file().with_name('31_witnesses.json.gz').read_bytes()))
    assert s1==obj['reference']and s2==obj['candidate']and obj['ratio']==RATIO
    rows=[]
    for k,ref,target,r in tests(spec,new,D):
        tri=obj['triples'][k]
        assert len(target)==len(tri)
        for i,(q,w)in enumerate(zip(target,tri)):
            assert p.triangle(ref,q,w),(k,i)
        rows.append(r);print('PASS',r,flush=True)
    print('PASS H30, relaxed envelope.',sum(x['triangles']for x in rows),'integer triangles.',round(time.perf_counter()-t,2),'s')
    return rows
if __name__=='__main__':verify()
