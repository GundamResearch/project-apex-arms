"""Audit the five named histories from C17. Observe existing states before the final attempted feeding."""
from pathlib import Path
import hashlib,csv,ctypes as C,sys,os,json,math,statistics,tempfile,importlib.util,io,gzip
H=Path(__file__).resolve().parent
def module(name):
    spec=importlib.util.spec_from_file_location(name,H/(name+'.py'))
    a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);return a
sim=module('run_world')
D=H/'profiles' if (H/'world.c').exists() else H.parent/'results/release/portraits'
def read(k):return json.loads((D/(k+'.json')).read_bytes())
def sheet(x):
    s=io.StringIO();c=csv.DictWriter(s,x[0].keys(),lineterminator='\n');c.writeheader();c.writerows(x)
    return s.getvalue().encode()
class Observe:
    def __init__(self,lib):
        self.lib=lib
        self.nobs=0
    def __getattr__(self,name):
        return self.hook if name=='encounter' else getattr(self.lib,name)
    @property
    def hook(self):
        def wrapper(animals,pop,*args):
            if sum(pop[::4]):
                self.nobs+=1;self.t=int(args[-2]);self.alive=list(pop[::4])
                self.snap=C.string_at(C.addressof(animals),C.sizeof(animals))
                assert self.nobs==self.t+1
            self.lib.encounter(animals,pop,*args)
        return wrapper
def choose(group,traits):
    v=[[row[k] for k in traits['genes']] for row in group]
    hit=list(map(statistics.median,zip(*v)))
    gap=[hi-lo for lo,hi in zip(traits['lo'],traits['hi'])]
    loss=[math.fsum(((a-b)/c)**2 for a,b,c in zip(x,hit,gap)) for x in v]
    j=loss.index(min(loss))
    return j,loss[j]
def run(lib):
    store=json.loads((sim.HERE/'conditions.json').read_bytes())
    spec=next(x for x in store['plans'] if x['cell']==587);refs=sim.reference()
    get=lambda name:sim.buffer(name,store['files'][name])
    geo=[get(q) for q in ['grid','plane','poses','spec']]
    gene=read('traits')
    all0=[];choices=[]
    for rep in [0,61,73,50,48]:
        reader=Observe(lib)
        inp=[get(k) for k in spec['inputs']]
        final,ad,hist,cost=sim.evaluate(reader,store,geo,spec,rep,inp)
        reference=refs[587,rep]
        assert final==sum(reference['terminal'],[])
        assert max(abs(x-y)/max(1,abs(y)) for x,y in zip(ad,reference['adult']))<1e-9
        assert max(abs(x-y)/max(1,abs(y)) for x,y in zip(hist,sum(reference['history'],[])))<2e-7
        pool=(C.c_double*(8*6*64*26)).from_buffer_copy(reader.snap)
        group=[]
        for r,n in enumerate(reader.alive):
            for slot in range(n):
                off=(r*6*64+slot)*26;g=pool[off:off+26]
                assert all(q-1e-12<=x<=y+1e-12 for q,x,y in zip(gene['lo'],g,gene['hi']))
                group.append(dict(rep=rep,seed=spec['seed']+rep,step=reader.t+1,region=gene['regions'][r],slot=slot,
                      **dict(zip(gene['genes'],g))))
        idx,loss=choose(group,gene)
        rec=group[idx]
        choices.append(dict(n=len(group),score=loss,**rec))
        all0+=group
        print(rep,reader.t+1,len(group),rec['region'],rec['slot'],round(loss,7),flush=True)
    if '--write' in sys.argv and not (H/'world.c').exists():
        (D/'adults.csv.gz').write_bytes(gzip.compress(sheet(all0),mtime=0))
        (D/'examples.csv').write_bytes(sheet(choices))
    for fname,rows in [('adults.csv.gz',all0),('examples.csv',choices)]:
        with (gzip.open(D/fname,'rt',encoding='utf-8') if fname.endswith('.gz') else (D/fname).open()) as f:target=list(csv.DictReader(f))
        assert len(target)==len(rows)
        for row,expected in zip(rows,target):
            for k,v in row.items():
                if isinstance(v,float):assert abs(float(expected[k])-v)<1e-10
                else: assert expected[k]==str(v)
    print('PASS',len(all0),'adult records and',len(choices),'examples')
def main():
    if not __debug__:raise ValueError('Enable assertions')
    if (H/'MANIFEST.csv').exists():
        for r in csv.DictReader((H/'MANIFEST.csv').open(encoding='utf-8',newline='')):
            assert hashlib.sha256((H/r['path']).read_bytes()).hexdigest()==r['sha256']
    with tempfile.TemporaryDirectory() as td:
        lib=sim.build(Path(td),False)
        try:run(lib)
        finally:
            if os.name=='nt':
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)
if __name__=='__main__':main()
