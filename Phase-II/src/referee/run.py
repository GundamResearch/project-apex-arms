"""Run the complete lightweight review, in order, with no network calls."""
import sys,hashlib,pathlib,time
from pathlib import Path
def check():
    src=Path(__file__).resolve().parent
    manifest=src/'SHA256.tsv'
    if manifest.is_file():
        for item in manifest.read_text(encoding='utf-8').splitlines():
            code,key=item.split('\t')
            f=(src/key).resolve()
            if not f.is_relative_to(src) or hashlib.sha256(f.read_bytes()).hexdigest()!=code:
                raise ValueError(key)
        print('Input hashes verified.',flush=True)
if __name__=='__main__':
    start=time.perf_counter()
    check()
    from positive import test
    from bilateral import bilateral
    from verify import exclusion,DEST
    from menu import graph
    from feedback import verify
    test()
    bilateral()
    exclusion()
    graph()
    verify()
    print('PASS. Independent contact and choice review with original shoulder certificate replay.')
    print('Elapsed %.2f seconds. Records in'% (time.perf_counter()-start),DEST)
