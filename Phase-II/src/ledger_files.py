"""Generate or verify the hash ledger for local research batches. No external paths."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,json,io,gzip,time,hashlib,os,argparse,stat,sys
P=Path(__file__).resolve().parents[1]
F=P/'results/release'
LEDGER=F/'research_files.csv.gz'
def link(p):
    return p.is_symlink() or bool(getattr(p.lstat(),'st_file_attributes',0)&stat.FILE_ATTRIBUTE_REPARSE_POINT)
def walk(d):
    for f in sorted(d.iterdir(),key=lambda p:p.name.lower()):
        if link(f):raise RuntimeError('Cannot catalogue link '+str(f))
        if f==F:continue
        if f.is_dir():yield from walk(f)
        elif f.is_file():yield f
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while raw:=f.read(1024*1024):h.update(raw)
    return h.hexdigest()
def info(f):
    t=f.stat()
    return t.st_size,t.st_mtime_ns
def run(n,mode,selector):
    if not __debug__:raise ValueError('Do not use -O')
    start=time.perf_counter()
    if mode in ('create','update') and selector:raise ValueError('Do not restrict new ledgers')
    old={}
    if mode in ('update','verify'):
        with gzip.open(LEDGER,'rt',encoding='utf-8',newline='') as f:
            for r in csv.DictReader(f):
                if r['path'].startswith(selector):old[r['path']]=(int(r['bytes']),int(r['mtime_ns']),r['sha256'])
        if mode=='verify' and not old:raise KeyError('empty file selection')
    keys=[(f.relative_to(P).as_posix(),f) for tree in ['data','results'] for f in walk(P/tree) if f.relative_to(P).as_posix().startswith(selector)]
    if mode=='verify':
        paths={k for k,_ in keys}
        if paths!=set(old):raise RuntimeError('Files missing or added '+str(sorted(paths^set(old))[:7]))
    def visit(pair):
        key,f=pair;a,b=info(f)
        if mode=='update' and key in old and old[key][:2]==(a,b):return key,a,b,old[key][2],0
        h=digest(f)
        if info(f)!=(a,b):raise RuntimeError('Changed during check '+key)
        if mode=='verify' and (old[key][2]!=h or old[key][0]!=a):raise ValueError(key)
        return key,a,b,h,1
    s=io.StringIO();w=csv.writer(s,lineterminator='\n');w.writerow(['path','bytes','mtime_ns','sha256'])
    count=0;size=0;checked=0
    with ThreadPoolExecutor(n) as service:
        for begin in range(0,len(keys),2500):
            for key,a,b,h,k in service.map(visit,keys[begin:begin+2500]):
                w.writerow((key,a,b,h))
                count+=1;size+=a;checked+=k
            if begin%20000==0:print(mode,count,checked,size,round(time.perf_counter()-start,1),flush=True)
    if mode!='verify':
        f=LEDGER.with_suffix('.partial')
        f.write_bytes(gzip.compress(s.getvalue().encode(),compresslevel=5,mtime=0))
        f.replace(LEDGER)
        (F/'research_inventory.json').write_text(json.dumps(dict(in_scope='data and results except results/release',
            size=size,count=count,sha256=digest(LEDGER)),indent=2)+'\n',encoding='utf-8')
    print('PASS',mode,count,'entries',size,'bytes',checked,'read directly',round(time.perf_counter()-start,2),'seconds',flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('mode',choices=['verify','create','update'],default='verify',nargs='?')
    q.add_argument('--prefix',default='')
    q.add_argument('--jobs',type=int,default=5)
    a=q.parse_args();run(a.jobs,a.mode,a.prefix)
