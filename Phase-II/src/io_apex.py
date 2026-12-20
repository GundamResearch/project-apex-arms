"""Portable file and input conventions. Scripts never write into reference data."""
from pathlib import Path
import os,json,hashlib,csv,datetime
ROOT=Path(__file__).resolve().parents[1]
INPUT=ROOT/'data'
RAW=INPUT/'raw'
OUT=Path(os.environ.get('APEX_OUTPUT',ROOT/'results')).resolve()
def sha(f):
    with Path(f).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()
def get(f):
    return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def put(f,data):
    f=Path(f);f.parent.mkdir(exist_ok=True,parents=True)
    tmp=f.with_suffix(f.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(f)
def readcsv(f):
    with Path(f).open(encoding='utf-8-sig',newline='') as fh:return list(csv.DictReader(fh))
def dump(f,rows,fields=None):
    f=Path(f);f.parent.mkdir(exist_ok=True,parents=True)
    tmp=f.with_suffix(f.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=fields or list(rows[0]))
        w.writeheader();w.writerows(rows)
    tmp.replace(f)
def verify_raw():
    recs=readcsv(INPUT/'sources.csv')
    for r in recs:
        f=ROOT/r['file']
        if f.stat().st_size!=int(r['bytes']) or sha(f)!=r['sha256']:
            raise ValueError('input mismatch: '+str(f))
    return len(recs)
def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
