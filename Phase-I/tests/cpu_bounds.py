"""Analytical Q4 time bound on 3,072 full histories. One case is included in the public archive."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'publication/source')]
from common import *
from concurrent.futures import ThreadPoolExecutor
import bound as m
import shutil,gzip,io,time
F=RES/'clock20';F.mkdir(exist_ok=True)
def initial():
    spec=ROOT/'docs/Clock20.md';shutil.copyfile(spec,m.DATA.parent/'protocols'/spec.name)
    ref=m.endpoints()
    h=dict(policy=sha(spec),method=sha(__file__),analytical=sha(m.witness.__file__),cpu=sha(m.__file__),original=sha(m.DATA/'Slide19_windows.csv'))
    lock=F/'plan.json'
    if not lock.exists():
        writej(lock,h);checkpoint('Clock20_spec',sha=sha(spec),plan=sha(lock))
    assert h==readj(lock)
    data={};loads={}
    for c,b,l in sorted({k[:3]for k in ref}):
        file=f'N_{c}_{b}_{l}_local/loads.npz'
        src=RES/'smooth17/runs'/file
        if not src.is_file():src=RES/'scale18/runs'/file
        hs=sha(src)
        assert all(hs==ref[c,b,l,j,k][2]for j in m.SHAFT for k in ['point','slide'])
        with np.load(src)as d:z=d['wrench']
        assert z.shape==(20000,4,4)
        if c=='P01':data[b,l]=z
        loads[c,b,l]=m.sosfilt(m.FILTER,z,axis=0)
    assert len(loads)==384
    file=m.DATA/'Clock20_P01.csv.gz'
    if not file.exists():
        a=io.BytesIO()
        a.write(('body_index,law_index,step,'+','.join(kind+str(j)for j in m.SHAFT for kind in ['F','Mx','My','T'])+'\n').encode('ascii'))
        for i,pair in enumerate(m.ORDER):
            x=np.empty((20000,19))
            x[:,0]=i//2;x[:,1]=i%2;x[:,2]=np.arange(1,20001)
            x[:,3:]=data[pair].reshape(-1,16)
            np.savetxt(a,x,delimiter=',',fmt=['%d']*3+['%.17g']*16)
        file.write_bytes(gzip.compress(a.getvalue(),compresslevel=4,mtime=0))
    for k,v in m.load_example().items():assert np.array_equal(loads[k],v)
    return loads,ref
def batch(q):
    b,j=q;path=F/f'{b}_{j}.json'
    if not path.is_file():
        outputs=m.series(b,j,loads,ref)
        assert len(outputs)==256
        writej(path,outputs)
    return readj(path)
if __name__=='__main__':
    start=time.perf_counter()
    loads,ref=initial();print('All raw loads matched and filtered.',flush=True)
    with ThreadPoolExecutor(max_workers=4)as pool:
        rows=sum(pool.map(batch,m.itertools.product('SBL',m.SHAFT)),[])
    assert len(rows)==3072
    table(F/'checks.csv',rows)
    shutil.copyfile(F/'checks.csv',m.DATA/'Clock20_checks.csv')
    result=m.info(rows);result['elapsed']=time.perf_counter()-start
    writej(F/'result.json',result)
    print(result)
    checkpoint('Clock20_done',sha=sha(F/'checks.csv'),**result)
