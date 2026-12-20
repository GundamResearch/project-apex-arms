"""Finite-grid proofs for 04. Uses Python 3.10+ only. --native adds a C17 audit."""
from pathlib import Path
from collections import defaultdict
import csv,gzip,hashlib,sys,importlib.util,json,math,random,time,os,subprocess,shutil,tempfile,ctypes as C
from itertools import product
from functools import reduce
from operator import or_
H=Path(__file__).resolve().parent
D=H/'choice'
if not D.is_dir():D=H.parent/'results/release/choice'
FULL=(1<<609)-1
def module(name):
    spec=importlib.util.spec_from_file_location(name,H/(name+'.py'))
    a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);return a
bit=module('both_bits');one=module('cue_check')
def read(name):return json.loads((D/(name+'.json')).read_bytes())
def rows(name):
    with (D/(name+'.csv')).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def decode(flags,j):
    start=j*246*77
    v=[int.from_bytes(flags[i:i+77],'little') for i in range(start,start+246*77,77)]
    assert all(0<=w<=FULL for w in v)
    return [v[t:t+41] for t in range(0,246,41)]
def check_small():
    rng=random.Random(608114)
    tests=0
    for k in range(75):
        n=2+k%8;q=1+k%6;p=1+k%10;v=(1<<n)-1
        g=[[rng.getrandbits(n) for i in range(p)] for t in range(q)]
        totals=[sum(max((u&mask).bit_count() for u in a)+max((u&(v^mask)).bit_count() for u in a)
                for a in g) for mask in range(1<<(n-1))]
        ideal=max(totals)
        assert bit.walk(g,0)['value']==ideal
        a=[[[u>>i&1 for i in range(n)] for u in y] for y in g]
        assert one.count_bound(a,ideal)[0]==totals.count(ideal)
        tests+=1
    return tests
def count(g,mask):
    return sum(max((a&mask).bit_count() for a in y) for y in g)
def spans(name):
    geometry=read('mount')[name];rows0=rows(name+'_readings')
    a=geometry['axis'];o=geometry['anchor'];p=geometry['p'];q=geometry['q'];v=geometry['offset']
    P=math.hypot(*p)*1000;Q=math.hypot(*q)*1000
    assert abs(math.hypot(*v)-.018)<1e-13
    theta=math.radians(geometry['rotation']);c=math.cos(theta);s=math.sin(theta)
    out=[]
    for i,r in enumerate(rows0):
        b,j=divmod(i,29);L=.9+.025*b;d=-70+5*j
        assert int(r['index'])==i and int(r['exchange'])==d
        y=[(L-d/P)*f+(L+d/Q)*h+w for f,h,w in zip(p,q,v)]
        rot=c*y[1]+s*(a[2]*y[0]-a[0]*y[2])+(1-c)*a[1]*sum(w*t for w,t in zip(a,y))
        val=-2000*(o[1]+rot)
        assert abs(val-float(r['distance']))<1e-9 and float(r['stop'])>=geometry['rotation']
        out.append(val)
    return out,geometry['cut']
def allocate(d,index):
    return sum(1<<i for i in range(609) if (i//29 if d==0 else i%29)==index)
levels=[[allocate(d,i) for i in range(n)] for d,n in enumerate((21,29))]
def evaluate(g,ds,masks,r,f):
    assert sum(reduce(or_,a).bit_count() for a in g)==int(ds['available'])
    base=count(g,FULL);assert base==int(ds['only_mass'])
    for t,k in enumerate(['length','allocation']):
        a=levels[t]
        u=[[[int((z&m).bit_count()) for m in a] for z in task] for task in g]
        n=len(a)
        assert sum(sum(map(max,zip(*y))) for y in u)==int(ds['known_'+k])
        w=masks[k]
        mask=int(w['mask']);assert 0<=mask<2**n and not mask&1
        b=sum(m for i,m in enumerate(a) if mask>>i&1)
        value=count(g,b)+count(g,FULL^b)
        assert value==int(w['score'])==int(ds[k+'_score'])
        tie,work=one.count_bound(u,value)
        assert tie==int(w['ties'])==int(ds[k+'_ties'])
        cut=0;best=0
        for col in a:
            cut|=col
            best=max(best,count(g,cut)+count(g,FULL^cut))
        assert best==int(w['contiguous'])
    witness=bit.score(g,r['choices'])
    assert witness==r['value']==int(ds['joint_value'])
    certified=bit.walk(g,max(int(w['score']) for w in masks.values()),300000000)
    assert certified['value']==witness and certified['independent']==r['independent']
    if f is not None:
        X=b''.join(z.to_bytes(77,'little') for task in g for z in task)
        buf=b''.join(UNPACK[o] for o in X)
        buf=b''.join(buf[i:i+609] for i in range(0,len(buf),616))
        tally=(C.c_int64*3)()
        assert f(buf,609,6,41,witness+1,tally)==0
        assert not witness or f(buf,609,6,41,witness,tally)==witness
    return witness
UNPACK=[bytes((i>>k)&1 for k in range(8)) for i in range(256)]
FROZEN=((20,20,8,6,4,9),(20,20,20,19,16,15))
def frozen(g,val,cut,eps):
    a,b=[[y[k+20] for k,y in zip(row,g)] for row in FROZEN]
    l=sum(1<<i for i,v in enumerate(val) if v+eps<cut)
    h=sum(1<<i for i,v in enumerate(val) if v-eps>=cut)
    n=FULL^l^h
    each=sum(((x&l)|(y&h)|(x&y&n)).bit_count() for x,y in zip(a,b))
    return each,n.bit_count()
def native(temp):
    c=os.getenv('CC') or shutil.which('clang') or shutil.which('gcc')
    if c:cc=[c]
    elif importlib.util.find_spec('ziglang'):cc=[sys.executable,'-m','ziglang','cc']
    elif shutil.which('zig'):cc=['zig','cc']
    else:raise RuntimeError('Set CC to a C17 compiler, install ziglang or skip --native')
    so=Path(temp)/('audit.dll' if os.name=='nt' else 'audit.so')
    subprocess.run(cc+['-O3','-std=c17','-fPIC','-shared',str(H/'check_joint.c'),'-o',str(so)],cwd=temp,check=True)
    lib=C.CDLL(str(so));f=lib.reject;f.restype=C.c_int
    f.argtypes=[C.c_char_p,C.c_int,C.c_int,C.c_int,C.c_int,C.c_void_p]
    return lib,f
def fixed_checks(g,j,scores):
    # Re-count fixed sign of exchange vs fully known length, using restricted grids.
    for name,choices,outer,abits,bbits in grids:
        a=[[y[i] for i in choices] for y in g]
        s=scores[name,j]
        assert count(a,abits)+count(a,bbits)==int(s['split'])
        assert sum(count(a,k) for k in outer)==int(s['length'])
        assert count(a,abits|bbits)==int(s['mass'])
def subsets():
    for name in ['original']+['growth'+p+q for p in '01' for q in '01']+['command'+str(i) for i in range(4)]:
        xy=name.startswith('growth')
        z=levels[0][int(name[-2])::2] if xy else levels[0]
        w=sum(levels[1][int(name[-1])::2]) if xy else FULL
        a=[k&w for k in z]
        c=sum(a);left=c&sum(levels[1][:15])
        yield name,range(int(name[-1]),41,4) if name.startswith('command') else range(41),a,left,c^left
grids=list(subsets())
def sweep_error(g,span,eps):
    # Simultaneous switches are grouped. No assumption on the recovered optimum.
    def undominated(seq):
        u=sorted(set(seq),key=int.bit_count,reverse=True)
        return [x for i,x in enumerate(u) if all(x&~y for y in u[:i])]
    def upper(a,b,c):
        return sum(max((x&a).bit_count()+(y&b).bit_count()+(x&y&c).bit_count() for x,y in pairs) for pairs in group)
    group=[]
    for task in g:
        w=undominated(task)
        group.append(list(product(w,w)))
    events=defaultdict(lambda:[0,0])
    for i,v in enumerate(span):
        events[v-eps][0]|=1<<i
        events[v+eps][1]|=1<<i
    A=0;B=FULL
    best=upper(A,B,0)
    for _,(enter,leave) in sorted(events.items()):
        A|=leave;B&=~enter
        best=max(best,upper(A,B,FULL^A^B))
    return best
def read_once(g,span,cut,err):
    a,b=[[y[k+20] for k,y in zip(row,g)] for row in FROZEN]
    total=0
    for i,v in enumerate(span):
        x,y=(sum((u>>i)&1 for u in task) for task in (a,b))
        total+=x if v+err<cut else y if v-err>=cut else min(x,y)
    return total
def normal(f):
    small=check_small()
    cf=rows('counts');by={(int(r['condition']),r['axis']):r for r in rows('mask')}
    cube=gzip.decompress((D/'flags.bin.gz').read_bytes())
    assert len(cube)==450*246*77 and hashlib.sha256(cube).hexdigest()==read('experiment')['flagsha']
    restricted={(r['grid'],int(r['condition'])):r for r in rows('grids')}
    rules=read('response')
    poses={k:(*spans(k),rows(k+'_transfer')) for k in ['pilot','transfer']}
    jj=[202] if '--example' in sys.argv else range(450)
    for j in jj:
        g=decode(cube,j);row=cf[j];ans=rules[j]
        assert int(row['condition'])==ans['condition']==j
        score=evaluate(g,row,{k:by[j,k] for k in ('length','allocation')},ans,f)
        fixed_checks(g,j,restricted)
        for k,(values,cut,store) in poses.items():
            m=sum(1<<i for i,u in enumerate(values) if u<cut)
            z=store[j]
            assert frozen(g,values,cut,0)[0]==int(z['frozen'])
            assert count(g,m)+count(g,FULL^m)==int(z['decoder'])
            if j==202:
                for p in rows(k+'_error'):
                    eps=float(p['radius'])
                    assert read_once(g,values,cut,eps)==int(p['whole_frozen'])
                    if k=='transfer' and eps in (0,.5,1,5,10,40,100,150):assert sweep_error(g,values,eps)==int(p['each'])
                    assert frozen(g,values,cut,float(p['radius']))==(int(p['frozen']),int(p['uncertain']))
        if j==202:print('Example',row['only_mass'],row['length_score'],row['known_length'],row['allocation_score'],score,row['available'],flush=True)
        if (j+1)%100==0:print('Verified',j+1,flush=True)
    if len(jj)==450:
        ahead=[int(w['allocation_score'])-int(w['known_length']) for w in cf]
        print('One allocation bit against complete length',sum(v>0 for v in ahead),ahead.count(0),sum(v<0 for v in ahead))
    print('PASS',len(jj),'joint optima,',2*len(jj),'scalar optima incl. tie counts,',small,'tiny exhaustive tests,',2*len(jj),'frozen rules. C17',f is not None)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    if (H/'MANIFEST.csv').exists():
        for r in csv.DictReader((H/'MANIFEST.csv').open(encoding='utf-8',newline='')):
            assert hashlib.sha256((H/r['path']).read_bytes()).hexdigest()==r['sha256']
    if '--native' in sys.argv:
        with tempfile.TemporaryDirectory() as where:
            lib,f=native(where)
            try:normal(f)
            finally:
                if os.name=='nt':
                    import _ctypes
                    _ctypes.FreeLibrary(lib._handle)
    else:normal(None)
