"""Second implementation. SQLite joins, missing-score stress and uncertainty."""
import sqlite3,csv,math,statistics,io,sys
from pathlib import Path
if not __debug__:raise RuntimeError('Run without -O')
R=Path(__file__).resolve().parent
db=sqlite3.connect(':memory:')
db.executescript("""CREATE TABLE t (b INT,food TEXT,route TEXT,g TEXT,j INT,k INT,r INT,s INT,enabled INT,n INT,e INT,L REAL,U REAL,PRIMARY KEY(j,s,enabled));""")
with (R/'records.csv').open() as f:
    rows=csv.reader(f)
    next(rows)
    db.executemany('INSERT INTO t VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',rows)
db.executescript("""
CREATE VIEW pairs AS SELECT a.j,a.s,a.g,a.n na,b.n nb,
 a.L/a.n al,b.L/b.n bl,a.U/a.n au,b.U/b.n bu
 FROM t a JOIN t b USING (j,s,g,r,food,route) WHERE a.enabled=1 AND b.enabled=0;
CREATE TEMP TABLE ok AS SELECT s FROM pairs GROUP BY s HAVING count(distinct g)=6 AND min(na)>0 AND min(nb)>0;
""")
assert db.execute('select count(*) from pairs').fetchone()[0]==9216
def query(sql):return dict((j,(n,l,u)) for j,n,l,u in db.execute('SELECT j,count(al-bl),avg(al-bl),avg(au-bu) FROM pairs '+sql+' GROUP BY j'))
base=query(''); shared=query('JOIN ok USING(s)')
assert len(base)==len(shared)==72
deltas=[]
with (R/'settings.csv').open() as f:
    for row in csv.DictReader(f):
        for prefix,table in [('',base),('common_',shared)]:
            n,l,u=table[int(row['setting'])]
            assert n==int(row[prefix+'n' if prefix else 'both'])
            deltas.extend([abs(l-float(row[prefix+'L'])),abs(u-float(row[prefix+'U']))])
assert len(deltas)==288 and max(deltas)<1.e-12
print('SQLite checked 288 estimates; max absolute discrepancy',max(deltas))
out=io.StringIO()
w=csv.writer(out,lineterminator='\n')
w.writerow(['setting','measure','paired_n','mean','simulation_se','lower_score','upper_score','reverse_pairs'])
for tag,lo,hi in [('L',-.65,.84),('U',-.65-1.61/3,.84+.75/3)]:
    flips=[];uncertain=[];reverse=0; sparse=[]
    for j in sorted(base):
        v=list(db.execute(f'SELECT a{tag},b{tag} FROM pairs WHERE j=?',(j,)))
        assert len(v)==128
        diff=[x-y for x,y in v if x!=None and y!=None]
        def bound(a,b):return statistics.fmean((x if x!=None else math.exp(a))-(y if y!=None else math.exp(b)) for x,y in v)
        lower,upper=bound(lo,hi),bound(hi,lo)
        m=statistics.fmean(diff);se=statistics.stdev(diff)/len(diff)**.5
        rev=sum(x>0 for x in diff);reverse+=rev
        if upper>=0:flips.append(j)
        if m+1.96*se>=0:uncertain.append(j)
        if rev*2>=len(diff):sparse.append(j)
        w.writerow([j,tag,len(diff),m,se,lower,upper,rev])
    print(tag,'positive pairs',reverse,'cells admitting nonnegative score',len(flips),'cells with upper nominal limit >=0',len(uncertain),'cells with at least half positive pairs',sparse)
if '--build' in sys.argv:(R/'stress.csv').write_bytes(out.getvalue().encode())
else:
    left=list(csv.reader(io.StringIO(out.getvalue())));right=list(csv.reader((R/'stress.csv').open()))
    assert left[0]==right[0] and len(left)==len(right)==145
    for a,b in zip(left[1:],right[1:]):
        assert a[:3]==b[:3] and a[-1]==b[-1] and all(abs(float(i)-float(j))<1e-12 for i,j in zip(a[3:-1],b[3:-1]))
    print('PASS: 144 stress rows')
