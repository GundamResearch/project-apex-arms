"""Trace extension public endpoints to raw configuration, binary, metadata and per-quarter stress peaks.
This is deliberately independent of the exporters and uses file hashes and arithmetic on raw CSV rows.
"""
from pathlib import Path
import os,csv,hashlib,gzip,json,io,functools,time,collections
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'
DATA=Path(os.getenv('APEX_PUBLIC_TEST',ROOT/'publication'))/'data'
STUDIES=[('factor12',['F12_'+k for k in 'NMHK']),('transfer13',['T13_'+k for k in ['pilot','choose','test','half','free']])]
STUDIES.extend((k,[s+'_runs'])for k,s in zip('gradient14 replica14 coverage14 decision14 universal15 inset15 corridor16c smooth17'.split(),'M14 C14 U14 Z14 V15 W15 L16 B17'.split()))
PARTS=[side+'Mid'+zone for side in ('Left','Right')for zone in ('Shank','Tarsus','Thigh')]
def digest(b):return hashlib.sha256(b).hexdigest()
@functools.lru_cache(None)
def binary(s):
    p=(ROOT/s).resolve();assert p.is_relative_to((ROOT/'build').resolve())
    return digest(p.read_bytes())
@functools.lru_cache(None)
def config(s):
    p=(ROOT/s/'configuration.xml.gz').resolve();assert p.is_relative_to(RES.resolve())
    return digest(gzip.decompress(p.read_bytes()))
def inspect(args):
    folder,name,row=args;t=folder=='transfer13'
    u=RES/folder/'runs'/name
    b=(u/'meta.json').read_bytes()
    assert digest(b)==row['meta' if t else 'sha_meta'],u
    d=json.loads(b)
    assert d['trial']==name and d['case']==row['case'] and int(row['us'])==d['us'],name
    assert d['exe_sha']==binary(d['binary']),name
    raw=f'results/{folder}/inputs/'+row['key'] if t else d['src']
    assert config(raw)==d['source_sha']==row['xml'if t else'sha_xml'],name
    for key in ('mass_kg','travel_m','steps','mechanical_J','metabolic_J'):
        assert float(row[key])==d[key],(name,key)
    for key in ('complete','comparable','qualified'):
        assert (row[key]in ('1','True'))==bool(d[key]),(name,key)
    fg=(u/'bins.csv.gz').read_bytes()
    if not t:assert digest(fg)==row['sha_bins'],name
    bins=list(csv.DictReader(io.StringIO(gzip.decompress(fg).decode('utf-8-sig'))))
    assert len(bins)==d['bins']==int(d['steps'])//(250000//d['us']),(name,len(bins),d['bins'])
    for i,a in enumerate(bins):
        assert int(a['end_step'])*d['us']==(i+1)*250000 and abs(float(a['end_s'])-(i+1)*.25)<2e-7,name
    out=collections.Counter(calls=1,quarters=len(bins),early=int(not d['complete']),steps=int(d['steps']))
    for i,part in enumerate(PARTS):
        assert float(row['peak'+str(i) if t else part+'_full'])==d['peak'+str(i)],(name,i)
        assert all(float(a['s'+str(i)])<=d['peak'+str(i)]for a in bins),(name,i)
    for sec in (1,2,5,10):
        vals=[row[(f's{j}'if t else part)+'_'+str(sec)] for j,part in enumerate(PARTS[:3]if t else PARTS)]
        if len(bins)<sec*4:
            assert all(not v for v in vals),(name,sec,'missing',vals)
            out['blank_values']+=len(vals)
            continue
        v=[max(float(a['s'+str(i)]) for a in bins[:sec*4]) for i in range(6)]
        expect=[max(v[i],v[i+3])for i in range(3)] if t else v
        assert list(map(float,vals))==expect,(name,sec,vals,expect)
        out['observed_values']+=len(vals)
    return out
def run():
    result={};total=collections.Counter();ts=time.perf_counter()
    with ThreadPoolExecutor(9)as pool:
        for folder,stems in STUDIES:
            jobs=[];r=collections.Counter()
            for stem in stems:
                with gzip.open(DATA/(stem+'.csv.gz'),'rt',encoding='utf-8-sig')as h:
                    for row in csv.DictReader(h):
                        name='_'.join(row[k]for k in (('key','contact','mode') if folder=='transfer13' else ('arm','case','cell','law','axis')))
                        jobs.append((folder,name,row))
            assert len(set(n for f,n,k in jobs))==len(jobs)
            assert {n for f,n,k in jobs}=={d.name for d in(RES/folder/'runs').iterdir()if d.is_dir()},folder
            for i in range(0,len(jobs),300):
                for counter in pool.map(inspect,jobs[i:i+300]):r.update(counter)
            result[folder]=dict(r);total.update(r);print(folder,dict(r),flush=True)
    assert total['calls']==19088
    data=dict(groups=result,total=dict(total),distinct_binaries=binary.cache_info().currsize,configuration_files=config.cache_info().currsize,seconds=time.perf_counter()-ts)
    (Path(os.getenv('APEX_RECHECK_DIR',ROOT/'logs'))/'extension-integrity.json').write_text(json.dumps(data,indent=2)+'\n','utf8')
    print('All linked.',dict(total))
if __name__=='__main__':run()
