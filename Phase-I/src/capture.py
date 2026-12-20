"""Save passive 10 kHz wrenches of a recomputed, dynamically changed morphology.
No elevated stress limit. Match solver steps, peak stress and travel against the original replay.
"""
from allocation import *
from ode import gzip,tempfile
from concurrent.futures import ThreadPoolExecutor
WD=RES/'captured'
def capture(tag,folder=FD/'ode',out=WD):
    path=folder/tag
    dest=out/tag;dest.mkdir(exist_ok=True,parents=True)
    t=time.perf_counter()
    data=gzip.decompress((path/'configuration.xml.gz').read_bytes())
    meta=readj(path/'meta.json')
    assert meta['options']['solver']=='local'
    old=meta['summary']
    with tempfile.TemporaryDirectory(dir=W,prefix='record_') as tmp:
        p=Path(tmp)
        (p/'src.xml').write_bytes(data);(p/'axes.flag').write_text('1')
        (p/'trace.flag').write_text('50')
        cmd=[ROOT/'third_party/route_local.exe','-c','src.xml','--simulationTimeLimit',str(old['target_s']),'--runTimeLimit','2']
        z=subprocess.run(cmd,cwd=p,capture_output=True,check=True,timeout=260)
        (dest/'replay.log').write_bytes(z.stdout+z.stderr)
        step=readtab(p/'summary.csv')[0]
        assert all(float(step[k])==old[k] for k in ['steps','travel_m','peak0','peak1','peak2','peak3','peak4','peak5'])
        assert not list(p.glob('*_invalid.txt'))
        rec=np.fromfile(p/'axes.f64',dtype='<f8').reshape(-1,6,19)
        shafts=[r.split()[1] for r in (p/'layout.txt').read_text().splitlines() if r.startswith('shaft')]
        assert len(rec)==int(old['steps'])
        np.savez_compressed(dest/'raw.npz',raw=rec[:,:,:13],names=shafts)
        filt=[]
        for b in BONES:
            j=shafts.index(b);M=rec[:,j,13:]
            filt.append(sosfilt(butter(2,5.,fs=10000.,output='sos'),M,axis=0))
        np.savez_compressed(dest/'loads.npz',filtered=np.stack(filt),names=BONES)
    row=dict(tag=tag,steps=int(old['steps']),peak_MPa=old['peak_MPa'],wall_s=time.perf_counter()-t,
        checksum=hashlib.sha256(data).hexdigest(),matches=True,shafts=','.join(BONES))
    writej(dest/'check.json',row);print(row,flush=True);return row
def main():
    cases=['wide_box_120_local_combined','wide_box_120_local_moved','femur_120_local_combined']
    with Meter('capture',.15) as mon:
        mon.stage='wrench_capture'
        with ThreadPoolExecutor(3) as ex:rows=list(ex.map(capture,cases))
    table(WD/'summary.csv',rows);checkpoint('wrench-replay',n=len(rows),steps=sum(v['steps'] for v in rows))
if __name__=='__main__':main()
