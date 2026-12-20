"""Passively observe three named coevolution histories through the ordinary C17 encounter function."""
import math,csv,sys,os,gzip,ctypes as C,tempfile,json
from pathlib import Path
import importlib.util
H=Path(__file__).resolve().parent
def module(name):
    spec=importlib.util.spec_from_file_location(name,H/(name+'.py'))
    a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);return a
d=module('atlas_directions')
sim=module('observed_individuals')
sim.sim.HERE=d.A/'world'
def run(lib):
    u=sim.sim
    store=json.loads((u.HERE/'conditions.json').read_bytes())
    get=lambda name:u.buffer(name,store['files'][name])
    geo=[get(q) for q in ['grid','plane','poses','spec']]
    refs=u.reference();traits=d.S
    targets=[x for x in d.compute()['candidates'] if x['selected']]
    adults=[];chosen=[]
    for q in sorted(targets,key=lambda p:p['selected']):
        j=q['cell'];rep=q['rep']
        spec=next(x for x in store['plans'] if x['cell']==j)
        assert spec['seed']+rep==q['seed']
        reader=sim.Observe(lib)
        final,ad,hist,cost=u.evaluate(reader,store,geo,spec,rep,[get(k) for k in spec['inputs']])
        reference=refs[j,rep]
        assert final==sum(reference['terminal'],[])
        assert sum(final[::4])==q['recruits']
        assert max(abs(x-y)/max(1,abs(y)) for x,y in zip(ad,reference['adult']))<1e-9
        assert max(abs(x-y)/max(1,abs(y)) for x,y in zip(hist,sum(reference['history'],[])))<2e-7
        assert reader.t==263 and sum(reader.alive)==q['n']
        test=next(x for x in store['plans'] if x['cell']==j+1)
        assert test['design']['branch']=='noarm' and test['seed']==spec['seed']
        end2,ad2,hist2,cost2=u.evaluate(lib,store,geo,test,rep,[get(k) for k in test['inputs']])
        ref2=refs[j+1,rep]
        assert end2==sum(ref2['terminal'],[])
        assert max(abs(x-y)/max(1,abs(y)) for x,y in zip(ad2,ref2['adult']))<1.e-9
        assert max(abs(x-y)/max(1,abs(y)) for x,y in zip(hist2,sum(ref2['history'],[])))<2.e-7
        with gzip.open(d.A/'switches.csv.gz','rt',encoding='utf-8',newline='') as f:
            y=next(k for k in csv.DictReader(f) if int(k['cell'])==j+1 and int(k['rep'])==rep)
        assert int(y['seed'])==q['seed'] and int(y['end'])==sum(end2[::4])
        for k in ['n','L','A','G','arm','head','learn','retain','social','carrion']:
            assert math.isclose(float(y[k]),ad2[store['variables'].index('focal.'+k)],rel_tol=1.e-10,abs_tol=1.e-10)
        pool=(C.c_double*(8*6*64*26)).from_buffer_copy(reader.snap)
        records=[]
        for r,n in enumerate(reader.alive):
            for slot in range(n):
                off=(r*6*64+slot)*26;g=pool[off:off+26]
                assert all(a-1e-12<=x<=b+1e-12 for a,x,b in zip(traits['lo'],g,traits['hi']))
                records.append(dict(cell=j,rep=rep,seed=q['seed'],step=264,region=traits['regions'][r],slot=slot,**dict(zip(d.names,g))))
        target=[q[k] for k in d.names]
        for k in d.names:
            assert abs(math.fsum(x[k] for x in records)/len(records)-q[k])<2.e-11
        distances=[d.dist([x[k] for k in d.names],target) for x in records]
        p=distances.index(min(distances))
        ident=records[p]
        chosen.append(dict(sample='B'+str(j),n=len(records),distance=distances[p],**ident))
        adults+=records
        print(j,rep,len(records),ident['region'],ident['slot'],q['recruits'],round(distances[p],6))
    for name,rows in [('examples',chosen),('pool',adults)]:
        if '--issue' in sys.argv and not d.LOCAL:(d.A/(name+'.csv')).write_bytes(d.csv_buffer(rows))
        d.check(name,rows)
    print('PASS',len(adults),'adults, all 26 coordinates,',len(chosen),'individuals and 3 paired contact controls, exact terminal censuses')
def main():
    d.main()
    with tempfile.TemporaryDirectory() as td:
        lib=sim.sim.build(Path(td),False)
        try:run(lib)
        finally:
            if os.name=='nt':
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)
if __name__=='__main__':main()