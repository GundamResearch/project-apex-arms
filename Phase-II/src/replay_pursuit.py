"""Reconstruct the CM4 paired estimates from exported populations and conditional branches."""
from pathlib import Path
from collections import defaultdict
import math,itertools,gzip,json,csv,hashlib,sys,importlib.util
H=Path(__file__).resolve().parent
D=H/'pursuit'
if not D.is_dir():D=H.parent/'results/release/pursuit'
def load(name):
    spec=importlib.util.spec_from_file_location(name,H/(name+'.py'))
    a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);return a
def inflate(name):return json.loads(gzip.decompress((D/(name+'.json.gz')).read_bytes()))
def rows(name):
    with (D/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def group(x):
    assert len(x)==19 and 0<=x[2]<=512
    q=[float(x[2]>0)]
    for start in (3,11):
        for k in (start,start+4):
            assert abs(math.fsum(x[k:k+3])-x[k+3])<2e-13
        q.extend((x[k]+x[k+4])/2 for k in range(start,start+3))
    return q
def walks(redo):
    controls=inflate('controls')
    cuts=defaultdict(dict);changes=0;branches=0
    if redo:
        test=load('arcs_check')
        test.ctx.prec=192
    for q in controls:
        bit=int(q['verdict'])
        assert bit==q['hit'] and bit in (0,1) and q['node'] not in cuts[q['world']]
        if redo:assert test.inspect(q['control'])['hit']==bit
        cuts[q['world']][q['node']]=str(bit)
    d={}
    with gzip.open(D/'cohorts.csv.gz','rt',encoding='utf-8',newline='') as f:
        for i,r in enumerate(itertools.islice(csv.reader(f),1,None)):
            x=list(map(float,r));k=divmod(i,2048)
            assert tuple(x[:2])==k
            q=group(x);d[k]=(q,q,q,q)
    assert len(d)==73728
    visited=set()
    for r in inflate('choices'):
        k=(r['cell'],r['key']);name=r['world'];edges=cuts[name]
        assert name==('c%02d_%04d'%k) and name not in visited
        visited.add(name)
        a={p:group(x) for p,x in r['leaves'].items()}
        assert set(a).isdisjoint(edges)
        assert set(a)|set(edges)=={''}|{s+t for s in edges for t in '01'}
        s=t=''
        while s in edges:s+='0'
        while t in edges:t+=edges[t]
        assert max(abs(q-w) for q,w in zip(a[s],d[k][0]))<2e-13
        lo=list(map(min,zip(*a.values())));hi=list(map(max,zip(*a.values())))
        d[k]=d[k][0],a[t],lo,hi
        changes+=int(lo[0]!=hi[0]);branches+=len(a)
    assert visited==set(cuts) and (len(controls),len(visited),changes,branches)==(1940,1808,8,3748)
    return d
def verify():
    if not __debug__:raise RuntimeError('Run without -O')
    if (H/'MANIFEST.csv').exists():
        for r in csv.DictReader((H/'MANIFEST.csv').open(encoding='utf-8',newline='')):
            assert hashlib.sha256((H/r['path']).read_bytes()).hexdigest()==r['sha256']
    redo='--arcs' in sys.argv
    d=walks(redo);a=load('replay_evidence')
    stats=rows('primary.csv')
    refined={(int(r['test']),r['metric'],r['contrast']):r for r in rows('refined.csv')}
    assert len(stats)==len(refined)==60
    columns='persistence early_X early_W early_V late_X late_W late_V'.split()
    worst=0.;res=0
    for r in stats:
        j,k,p=int(r['index']),r['metric'],r['contrast'];z=refined[j,k,p]
        i=columns.index(k);c=6*j
        weights={'match':[1,-1],'interaction_paid_B':[1,-1,-1,1],
                 'interaction_silent_F':[1,-1,0,0,-1,1]}[p]
        vals=[[],[],[],[]]
        for key in range(2048):
            cut=[(d[c+h,key],s) for h,s in enumerate(weights) if s]
            for n,row in enumerate(vals):
                row.append(math.fsum(s*b[n if n<2 or s>0 else 5-n][i] for b,s in cut))
        for l,b,y in [(0,'',r),(1,'refined_',z)]:
            m=a.summary([vals[l]],60)
            res+=int(m['low']>0 or m['high']<0)
            for field in ('estimate','mcse','low','high'):
                worst=max(worst,abs(m[field]-float(y[b+field])))
        for l,f in [(2,'minimum'),(3,'maximum')]:
            worst=max(worst,abs(math.fsum(vals[l])/len(vals[l])-float(z[f])))
        if k=='late_X' and p=='interaction_paid_B':
            print(r['library'],r['lag'],round(m['estimate'],6),round(m['low'],6),round(m['high'],6))
    print('Maximum error',worst,'Intervals excluding zero',res)
    assert res==0 and worst<2e-10
    print('PASS 73,728 assignments, 1,808 trees, 3,748 leaves, 60 original and 60 refined contrasts, 120 limits from alternative contact decisions.')
    print('192-bit evaluations completed' if redo else 'Using two stored decisions at 1,940 nodes. Add --arcs and python-flint to recompute the second.')
if __name__=='__main__':verify()
