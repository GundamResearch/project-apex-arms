"""Additional input registry for the extended trait analysis. Offline by default."""
from io_apex import ROOT,RAW,OUT,INPUT,put,readcsv,sha,dump,Path,get
T=INPUT/'traits'
MANIFEST=INPUT/'traits.csv'
def verify():
    rows=readcsv(MANIFEST)
    for r in rows:
        p=ROOT/r['file']
        if p.stat().st_size!=int(r['bytes']) or sha(p)!=r['sha256']:
            raise ValueError('trait input mismatch: '+str(p))
    return len(rows)
def recover():
    """Fetch only missing public HTTPS inputs, with size and content checks."""
    import requests,hashlib
    T.mkdir(parents=True,exist_ok=True)
    for r in readcsv(MANIFEST):
        p=ROOT/r['file']
        if p.is_file() or not r['source'].startswith('https://'):continue
        assert p.resolve().parent==T.resolve()
        a=requests.get(r['source'],timeout=45)
        a.raise_for_status()
        if hashlib.sha256(a.content).hexdigest()!=r['sha256']:raise ValueError(r['file'])
        p.write_bytes(a.content)
    return verify()
def register(src,name,credit,doi,source,role,terms='CC BY 4.0'):
    p=T/name
    assert p.resolve().parent==T.resolve()
    if not p.exists():p.write_bytes(src.read_bytes())
    assert sha(p)==sha(src)
    row=dict(file=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=sha(p),credit=credit,
             doi=doi,source=source,role=role,terms=terms)
    rows=readcsv(MANIFEST) if MANIFEST.is_file() else []
    if row not in rows:
        assert row['file'] not in {v['file'] for v in rows}
        dump(MANIFEST,rows+[row])
if __name__=='__main__':
    import sys
    print('Verified',recover() if '--get' in sys.argv else verify())