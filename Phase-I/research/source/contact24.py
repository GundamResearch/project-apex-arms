"""Audit every recorded box repair against a separately solved constrained system.
The matrix flag is reconstructed from the stream, never used to skip a repair.
"""
from post24 import *
sys.path.insert(0,str(ROOT/'tests'))
import box_kkt as kkt
def meta(path):
    q=jread(path)
    if q['repairs']:
        assert path.with_name('systems.bin.gz').is_file() and q['law']=='box'
        q['matrix']=True
    return q
def check24():
    kkt.OUT=LIVE;kkt.readj=meta
    M=metadata()
    disk=[];rows=[]
    for r in M.values():
        d=LIVE/'runs'/r['trial']
        assert dig(gzip.decompress((d/'bins.csv.gz').read_bytes()))==r['bins_sha']
        assert dig(gzip.decompress(path24(r['stem']).read_bytes()))==r['source_sha']
        if r['law']=='disk':
            a=csvin(d/'disk.csv')[0]
            assert int(a['nonconv'])==0 and float(a['relative_residual'])<=float(a['tol'])*(1+1.e-9)
            disk.append(dict(trial=r['trial'],**a))
        elif r['repairs']:
            rows+=kkt.trial(('runs',r['trial']))
    assert len(rows)==sum(r['repairs']for r in M.values()) and all(r['full']for r in rows)
    m={q:max(abs(r[q])for r in rows)for q in ['fixed','bvls','free','K','b','delta','frozen']}
    print(len(rows),'box systems',m)
    print(len(disk),'disk runs',max(float(r['relative_residual'])for r in disk))
    assert m['fixed']<1.e-11 and m['bvls']<1.e-9 and m['free']<1.e-7
    csvout('24_contact_repairs.csv',rows);csvout('24_disk.csv',disk)
    djson('24_contact_summary.json',dict(box_checked=len(rows),disk_checked=len(disk),max=m,
        disk_max=float(max(float(r['relative_residual'])for r in disk)),motion_jobs=len(M)))
if __name__=='__main__':check24()
