"""CPython 3.12, standard library. All denominators from observed adults."""
from pathlib import Path
from statistics import fmean as mean
import csv, collections, sys, hashlib, io, math
R=Path(__file__).resolve().parent
def solve(rows):
    cells=collections.defaultdict(dict)
    keys=collections.defaultdict(set)
    blockkeys={}
    for x in rows:
        b,j,r,s,on,n,end=map(int,(x[k] for k in 'block setting rep seed on adults recruits'.split()))
        g=x['guild']
        assert int(x['cell'])==j+1-on and on in (0,1) and 0<=r<128
        assert (n>0)==(end>0) and n>=0 and end>=0
        assert blockkeys.setdefault((b,r),s)==s
        key=(b,g,x['food'],x['route'],j)
        obs=cells[key].setdefault(s,{})
        assert on not in obs
        sums=list(map(float,(x['sum_L'],x['sum_U'])))
        assert all(math.isfinite(z) and ((n>0 and z>0) or n==z==0) for z in sums)
        obs[on]=[z/n for z in sums] if n else None
        if n:keys[s].add((g,on))
    assert len(cells)==72 and len(blockkeys)==len(set(blockkeys.values()))==1536
    common={s for s in keys if len(keys[s])==12}
    totals=collections.defaultdict(list)
    lines=io.StringIO()
    writer=csv.writer(lines,lineterminator='\n')
    writer.writerow('block guild food route setting both only_on only_off neither L U common_n common_L common_U'.split())
    signs=collections.Counter()
    for cell,obs in sorted(cells.items()):
        assert len(obs)==128
        pairs=[];shared=[];fates=collections.Counter()
        for s,d in obs.items():
            on,off=d[1],d[0]
            fates[bool(on),bool(off)]+=1
            if not(on and off):continue
            delta=[a-b for a,b in zip(on,off)]
            pairs.append(delta)
            if s in common:shared.append(delta)
            if cell[1]=='HR':signs[tuple((a>0)-(a<0) for a in delta)]+=1
        assert pairs and shared
        full=list(map(mean,zip(*pairs)))
        overlap=list(map(mean,zip(*shared)))
        writer.writerow([*cell,len(pairs),fates[1,0],fates[0,1],fates[0,0],*full,len(shared),*overlap])
        totals[cell[1]].append([*full,*overlap,len(pairs)])
    print('Common keys',len(common),'of 1536. HR signs (L,U)',dict(signs))
    print('guild   pairs     L        U       common L,U       negative cells L,U,common L,U')
    for g,rows in sorted(totals.items()):
        assert len(rows)==12
        cols=list(zip(*rows))
        print(f'{g:6s} {sum(cols[4]):5d}',*(f'{mean(x):+.6f}' for x in cols[:4]),*[sum(v<0 for v in x) for x in cols[:4]])
    return lines.getvalue().encode()
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    if '--build' not in sys.argv:
        for row in (R/'SHA256SUMS').read_text().splitlines():
            h,f=row.split('  ',1)
            assert hashlib.sha256((R/f).read_bytes()).hexdigest()==h,f
    with (R/'records.csv').open(encoding='utf8',newline='') as f:result=solve(csv.DictReader(f))
    if '--build' in sys.argv:(R/'settings.csv').write_bytes(result)
    else:
        forecasts=list(csv.reader(io.StringIO(result.decode())))
        actual=list(csv.reader(io.StringIO((R/'settings.csv').read_text())))
        assert len(actual)==len(forecasts) and actual[0]==forecasts[0]
        for a,b in zip(forecasts[1:],actual[1:]):
            assert a[:9]==b[:9] and len(a)==len(b) and all(abs(float(u)-float(v))<1e-12 for u,v in zip(a[9:],b[9:]))
        print('PASS: checksums and 72 cell summaries')
