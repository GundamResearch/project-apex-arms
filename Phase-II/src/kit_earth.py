"""Build a portable source-only C17 check of actual BK runs.
Numerical inputs are extracted, never inferred from endpoint records.
"""
from branches import *
from pathlib import Path
import zlib,hashlib,os,csv
from io_apex import dump,get,sha,ROOT
from shutil import copyfile
FOLDER=ROOT/'results/release/world'
PICK=[517,531,545,559,573,587,581]
def write(folder,name,x):
    x=np.ascontiguousarray(x)
    assert x.flags.c_contiguous
    with (folder/(name+'.z')).open('wb') as out:
        obj=zlib.compressobj(5)
        ptr=memoryview(x).cast('B')
        for i in range(0,len(ptr),1<<21):out.write(obj.compress(ptr[i:i+(1<<21)]))
        out.write(obj.flush())
    return dict(name=name,shape=list(x.shape),type=str(x.dtype),bytes=x.nbytes,raw=hashlib.sha256(x).hexdigest())
def extract():
    folder=FOLDER;folder.mkdir(exist_ok=True,parents=True)
    plan=get(BK/'plan.json')
    code=program(('assay.h','arena.h','ledger.h','snapshot.h'))
    (folder/'world.c').write_text(code,encoding='utf-8',newline='\n')
    configs=design()
    targets=[];index=[];check={}
    for i in PICK:
        h=plan['cells'][i]
        w=make(configs[i],0)
        assert h['label']==configs[i] and w.seed==h['first']['seed']
        src=BK/f'p{i//3:04d}.npz'
        meta=get(src.with_suffix('.json'));assert meta['sha']==sha(src)
        assert meta['cells'][i%3]==i and h['last_seed']==w.seed+127
        prep=prepare(w,64,1,KEYS)
        inputs=[]
        for name,x in zip(('keys','coefficients','traits','initial','environment','connections'),prep):
            if name=='keys':
                assert list(map(int,x))==[w.seed,0]
                continue
            tag0=name if name in ('environment','connections') else f'{name}_{i}'
            if tag0 not in check:check[tag0]=write(folder,tag0,x)
            else:assert check[tag0]['raw']==hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
            inputs.append(tag0)
        index.append(dict(cell=i,guild=w.competitor,stage=w.stage,mutating_prey=w.prey,seed=w.seed,inputs=inputs,
                      source=src.name,source_sha256=meta['sha'],design=h['label']))
        with np.load(src) as a:
            for j in range(128):
                k=j+128*(i%3)
                targets.append(dict(cell=i,rep=j,terminal=a['terminal'][k].tolist(),adult=a['adult'][k].tolist(),
                                  history=a['trend'][k].tolist()))
    for name,x in zip(('grid','plane','poses','spec'),shape_files('trunk',False,False)):
        check[name]=write(folder,name,x)
        print(name,check[name]['bytes'],(folder/(name+'.z')).stat().st_size,flush=True)
    (folder/'expected.json.z').write_bytes(zlib.compress(json.dumps(targets,separators=(',',':')).encode(),6))
    put(folder/'conditions.json',dict(plans=index,files=check,sites=KEYS,variables=ALL,parameters=PARAM,
                                     record=plan['history'],times=plan['ticks'],n=128))
    for name in ['default.csv','genes.csv']:copyfile(ECO/name,folder/name)
    print([(c['cell'],c['stage'],c['guild']) for c in index])
if __name__=='__main__':extract()
