"""Verify that the new work preserved the first campaign's raw inputs, science outputs and search sources."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import os,sys,time,hashlib,json,csv,gzip,io,stat
BASE=Path(__file__).resolve().parents[1]
ORIGINAL='23ecb7d1ff57621ccb670c587b3eea30e448a79e356ce50d27821dc139a03490'
def check():
    tic=time.perf_counter()
    before=gzip.decompress((BASE/'logs/initial-manifest.tsv.gz').read_bytes())
    assert hashlib.sha256(before).hexdigest()==ORIGINAL
    original=list(csv.DictReader(io.StringIO(before.decode('utf-8-sig')),delimiter='\t'))
    assert len(original)==len({v['path']for v in original})==191048
    # The telemetry table is regenerated, including new jobs, by hardware_report.py.
    groups={'results','src','data','build','third_party','lab'}
    chosen=[q for q in original if q['path'].split('/')[0] in groups and q['path']!='results/resource_log.csv']
    chosen+=[v for v in original if v['path']in {'logs/replay_seeds.csv','logs/web_release.json','离线实验室.zip'}]
    def same(record):
        p=record['path']
        assert not Path(p).is_absolute()and '..'not in Path(p).parts and ':'not in p
        f=BASE/p
        assert not f.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
        with f.open('rb')as z:
            assert os.fstat(z.fileno()).st_size==int(record['bytes']) and hashlib.file_digest(z,'sha256').hexdigest()==record['sha256'],p
        return int(record['bytes'])
    summed=0
    with ThreadPoolExecutor(max_workers=8)as pool:
        for i in range(0,len(chosen),5000):
            summed+=sum(pool.map(same,chosen[i:i+5000]))
            print('Compared',min(i+5000,len(chosen)),'of',len(chosen),flush=True)
    counts=Counter(x['path'].split('/')[0]for x in chosen)
    assert counts['results']==152339
    ledger=json.loads((BASE/'results/ledger/summary.json').read_text('utf8'))['totals']
    with (BASE/'publication/data/Counts.csv').open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
    assert int(rows[0]['integrations'])==ledger['integrated'] and int(rows[0]['steps'])==ledger['steps']
    totals={k:sum(int(x[k])for x in rows)for k in ('integrations','steps')}
    out=dict(initial_manifest=ORIGINAL,initial_paths=len(original),compared=len(chosen),bytes=summed,matched=dict(counts),
        regenerated='results/resource_log.csv',first_integrations=ledger['integrated'],first_steps=ledger['steps'],
        final_integrations=totals['integrations'],final_steps=totals['steps'],elapsed_s=time.perf_counter()-tic)
    print(json.dumps(out,ensure_ascii=False))
    if 'APEX_RECHECK_DIR'in os.environ:
        dest=Path(os.environ['APEX_RECHECK_DIR'])/'history.json'
        dest.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n','utf8')
if __name__=='__main__':check()
