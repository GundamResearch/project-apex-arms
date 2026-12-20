"""Shared project paths and deterministic file I/O. All positions, masses and times are SI."""
import os, sys, json, hashlib, time, csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data/raw'
IN=ROOT/'data/inputs'
RES=ROOT/'results'
LAB=ROOT/'lab'
W=Path(os.environ.get('APEX_TEMP',os.environ.get('TEMP','.')))
LOG=ROOT/'logs'
g=9.81
def pyval(a):
    if isinstance(a,np.ndarray):return a.tolist()
    if isinstance(a,np.generic):return a.item()
    if isinstance(a,Path):return str(a)
    raise TypeError(str(type(a)))
def writej(p,x):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=pyval,allow_nan=False),'utf8')
    tmp.replace(p)
def readj(p):return json.loads(Path(p).read_text('utf8'))
def table(p,rows,keys=None):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.partial')
    with tmp.open('w',encoding='utf-8-sig',newline='') as h:
        f=csv.DictWriter(h,fieldnames=keys or list(rows[0].keys()))
        f.writeheader();f.writerows(rows)
    tmp.replace(p)
def readtab(p):
    with Path(p).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def nvec(s):return np.fromstring(s,sep=' ')
def raw_gait(k='4'):return D/f'peerj-05-3420-s00{k}.xml'
def checkpoint(stage,**details):
    with (LOG/'checkpoints.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),stage=stage,**details),default=pyval,ensure_ascii=False)+'\n')