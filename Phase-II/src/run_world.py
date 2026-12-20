"""Portable CPU re-run of selected APEX four-guild histories from exogenous inputs.
Only the Python standard library and a C17 compiler are required. No NumPy or GPU.
"""
from pathlib import Path
import ctypes as C,hashlib,zlib,math,json,sys,os,subprocess,tempfile,shutil,time,struct,argparse,platform,csv
HERE=Path(__file__).resolve().parent
if not (HERE/'world.c').is_file():HERE=HERE.parent/'results/release/world'
def build(temp,vector):
    search=os.environ.get('CC')
    compiler=[search] if search else [shutil.which('clang') or shutil.which('gcc') or '']
    if not compiler[0]:
        import importlib.util
        if importlib.util.find_spec('ziglang'):compiler=[sys.executable,'-m','ziglang','cc']
        elif shutil.which('zig'):compiler=['zig','cc']
        else:raise RuntimeError('Install clang, GCC or zig cc, or set CC to the full compiler path')
    target=temp/('apex.dll' if os.name=='nt' else 'libapex.so')
    cmd=compiler+['-std=c17','-O3','-ffp-contract=off','-fno-fast-math','-fno-math-errno','-fPIC','-shared']
    if vector:
        cmd.append('-march=x86_64_v4' if ('ziglang' in compiler or 'zig' in compiler[0]) else '-march=x86-64-v4')
    cmd.extend([str(HERE/'world.c'),'-o',str(target)])
    if os.name!='nt':cmd+=['-lm']
    subprocess.run(cmd,check=True,cwd=temp)
    return C.CDLL(str(target))
def data(tag):
    return zlib.decompress((HERE/(tag+'.z')).read_bytes())
def reference():
    return {(x['cell'],x['rep']):x for x in json.loads(data('expected.json'))}
def buffer(f,desc):
    blob=data(f)
    assert len(blob)==desc['bytes'] and hashlib.sha256(blob).hexdigest()==desc['raw']
    return C.create_string_buffer(blob,len(blob))
def evaluate(lib,store,geos,config,rep,inputs):
    def apply(name,*args):
        call=getattr(lib,name);call.restype=None
        call(*args)
    def doubles(*dims):return (C.c_double*math.prod(dims))()
    def words(*dims):return (C.c_uint32*math.prod(dims))()
    def at(x,i,w):return C.byref(x,i*w*8)
    def total(buf,col):
        return math.fsum(buf[d*260+col] for d in range(8))
    cells=8;cap=64;ng=26
    words0=(C.c_uint32*2)(config['seed']+rep,0)
    pars,recipe,pop,envir,road=inputs
    pop=(C.c_uint32*32).from_buffer_copy(pop)
    nxt=words(32);moves=words(32);arrived=words(32)
    size=8*6*64
    animals=doubles(size,ng);young=doubles(size,ng)
    hit=words(8,4,64);victim=words(8,24,128);share=doubles(8,24,128)
    report=doubles(8,128,38);forage=doubles(8,256,9);bill=doubles(8,16)
    weight=words(size);cdf=words(size);fert=words(32)
    snap=doubles(8,260);qc=doubles(8,14)
    apply('start_life',recipe,pop,words0,pars,animals,size)
    record=[];error=0.;ticks=store['times']
    fields=[store['variables'].index(v) for v in store['record']]
    for t in range(264):
        env=at(envir,t,8*32)
        C.memset(hit,0,C.sizeof(hit))
        apply('encounter',animals,pop,words0,env,pars,*geos,hit,victim,share,report,t,8)
        apply('account',animals,pop,env,pars,hit,victim,share,report,forage,weight,bill,8)
        apply('prefix_life',weight,pop,cdf,fert,32)
        apply('inspect',pop,report,forage,bill,hit,weight,fert,qc,8)
        assert all(math.isfinite(x) for x in qc)
        error=max(error,max(abs(qc[i*14+k]) for i in range(8) for k in range(7,12)))
        if t in ticks:
            apply('snapshot',animals,pop,report,forage,bill,weight,fert,arrived,snap,8*260)
            record.append([total(snap,col) for col in fields])
        apply('recruit',animals,pop,pars,words0,recipe,at(road,t,64),cdf,fert,young,nxt,moves,t,32)
        animals,young=young,animals
        pop,nxt=nxt,pop
        arrived,moves=moves,arrived
    assert ticks[-1]==263 and error<1.e-9
    return list(pop),[total(snap,i) for i in range(260)],sum(record,[]),error
def check(folder,which,rep,v):
    if not __debug__:raise RuntimeError('Leave assertions on')
    assert sys.byteorder=='little' and C.sizeof(C.c_double)==8 and C.sizeof(C.c_uint32)==4
    stamp=time.perf_counter()
    if (HERE/'checksums.csv').exists():
        for r in csv.DictReader((HERE/'checksums.csv').open(encoding='utf8')):
            assert hashlib.sha256((HERE/r['path']).read_bytes()).hexdigest()==r['sha256'],r
    plan=json.loads((HERE/'conditions.json').read_text(encoding='utf-8'))
    lib=build(folder,v)
    try:run_compiled(lib,plan,which,rep,stamp)
    finally:
        if os.name=='nt':
            import _ctypes
            _ctypes.FreeLibrary(lib._handle)
def run_compiled(lib,plan,which,rep,stamp):
    configs={p['cell']:p for p in plan['plans']}
    choices=list(configs) if which=='all' else list(map(int,which.split(',')))
    trials=range(128) if rep=='all' else list(map(int,rep.split(',')))
    assert all(0<=i<128 for i in trials)
    get=lambda name:buffer(name,plan['files'][name])
    geos=[get(x) for x in ['grid','plane','poses','spec']]
    print('C17 ready |',len(choices)*len(trials),'worlds |',platform.system(),flush=True)
    refs=reference();steps=0;worst=0.;balance=0.;traced=0.
    for cell in choices:
        config=configs[cell];values=[get(x) for x in config['inputs']]
        n=0;alive=0
        for index in trials:
            before=time.perf_counter()
            terminal,adult,hist,cost=evaluate(lib,plan,geos,config,index,values)
            traced+=time.perf_counter()-before
            data=refs[cell,index]
            assert terminal==sum(data['terminal'],[]),(cell,index,terminal)
            def delta(a,b):
                assert len(a)==len(b) and all(math.isfinite(v) for v in a+b)
                return max(abs(v-q)/max(1.,abs(q)) for v,q in zip(a,b))
            err=delta(adult,data['adult'])
            assert err<1.e-9,(cell,index,err)
            # Trend recordings may be float32. Test on their recorded scale.
            u=delta(hist,sum(data['history'],[]))
            assert u<2.e-7,(cell,index,u)
            worst=max(worst,err);balance=max(cost,balance);n+=1;steps+=264
            census=[sum(terminal[k::4]) for k in range(4)]
            alive+=int(census[0]>0)
            if len(trials)<8:print('cell',cell,'rep',index,'terminal',census,'snapshot relative',format(err,'.3g'),'trend',format(u,'.3g'),flush=True)
        print('checked',cell,alive,'of',n,'focal lineages present',flush=True)
    print('PASS',steps,'updates | max scaled adult residual',format(worst,'.3g'),'ledger',format(balance,'.3g'),
          '| loop',round(traced,4),'s | wall',round(time.perf_counter()-stamp,4),'s',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cells',default='587')
    parser.add_argument('--rep',default='0,48')
    parser.add_argument('--avx512',action='store_true',help='Only run on compatible x86-64-v4 CPUs')
    args=parser.parse_args()
    # The OS reclaims the loaded module on exit. Unload first on Windows.
    with tempfile.TemporaryDirectory(prefix='apex_world_') as td:
        check(Path(td),args.cells,args.rep,args.avx512)
