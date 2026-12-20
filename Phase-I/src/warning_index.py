"""Detect ODE diagnostics in every retained solver log. Keep the original data intact."""
from common import *
from concurrent.futures import ThreadPoolExecutor
import re,collections
OUT=RES/'solver_review'
pat=re.compile(rb't=(\S+) ODE warning \d+ LCP internal error, s <= 0 \(s=([^\)]+)\)')
def parse(path):
    b=path.read_bytes()
    n=b.count(b'ODE warning')
    vals=pat.findall(b)
    h=hashlib.sha256(b).hexdigest()
    r=path.relative_to(RES)
    return dict(source=r.as_posix(),study=r.parts[0],lcp=b.count(b'LCP internal error'),warnings=n,observed=len(vals),negative=sum(float(i[1])<0 for i in vals),
       first=float(vals[0][0]) if vals else '',last=float(vals[-1][0]) if vals else '',bytes=len(b),sha256=h)
def main(first=False):
    t=time.perf_counter();files=[]
    for base,dirs,fn in os.walk(RES):
        if Path(base)==RES and first:
            dirs[:]=[d for d in dirs if d not in ('solver_review','foot_nodes','refine','fill_p','edge_fixed','edge_spring')]
        dirs.sort()
        if 'solver.log'in fn:
            p=Path(base)/'solver.log'
            if p.relative_to(RES).parts[0]=='foot_nodes'and first:continue
            files.append(p)
    files=sorted(files)+[RES/p/(k+'.log') for p in ['gait','gait2016']for k in ['4','5']]
    with ThreadPoolExecutor(18) as pool:rows=list(pool.map(parse,files))
    name='prior' if first else 'all'
    table(OUT/(name+'.csv'),rows)
    by=[]
    def result(key,a):
        return dict(study=key,files=len(a),warnings=sum(v['warnings']for v in a),flagged=sum(v['warnings']>0 for v in a),
          lcp=sum(v['lcp']for v in a),hit=sum(v['lcp']>0 for v in a),parsed=sum(v['observed']for v in a),negative=sum(v['negative']for v in a))
    for key in dict.fromkeys(v['study'] for v in rows):by.append(result(key,[v for v in rows if v['study']==key]))
    table(OUT/(name+'_summary.csv'),by)
    s=result(name,rows);s['elapsed_s']=time.perf_counter()-t
    writej(OUT/(name+'_summary.json'),s);print(s)
if __name__=='__main__':main('--prior'in sys.argv)
