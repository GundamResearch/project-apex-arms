"""Audited, *nonexhaustive* census of specified finished experiments.
No aggregation over simulations, validation replays, actuator masks, spatial sites or histories of unequal lengths.
"""
from io_apex import *
from collections import defaultdict,Counter
import json,os,sys,zipfile,hashlib,csv
W=OUT/'ecosystem/worlds';Z=OUT/'release';Z.mkdir(exist_ok=True,parents=True)
def census():
    log=[]
    def row(p,key,group,n,steps,probes,Q=None,usage='full'):
        f=p.relative_to(ROOT).as_posix()
        assert n>0 and steps>0 and probes>=0
        m,a,b=map(int,(n,steps,probes));assert (m,a,b)==(n,steps,probes)
        if Q is not None:assert int(sum(Q[:2])*24)==b,(key,Q,probes)
        if usage=='full':assert a%m==0 and a//m==264,key
        if usage=='exposure':assert a==132*m
        assert all(z['code']!=key for z in log)
        log.append(dict(code=key,section=group,unit=usage,assignments=m,scheduled_updates=a,predator_slots=b,
                         input=f,sha256=sha(p)))
    for k,j in [('BK','branches'),('BM','geography'),('BN','inheritance'),('BP3','deployment'),('BP6','repeat_gate/primary'),('BP6s','repeat_gate/sensitivity'),('BP7','swept/base'),('BP7s','swept/stress'),
               ('BP8','swept/repeat'),('BP9','swept/feedback'),('BI2','allometry'),('bounds','variation'),('N1','norms/main'),('N2','norms/extra')]:
        f=W/j/'size.json';v=get(f);n=v['count'];steps=v['states']
        q=get(W/j/'plan.json');assert int(q['rep'])*len(q['cells'])==n
        row(f,k,j,n,steps,v['trials'],usage='full' if steps==n*264 else 'varied')
    for key,j in [('BX','handling/primary'),('BX0','handling/negative'),('BXs','handling/sensitivity'),('CA0','handling/confirmation'),
             ('CA','gesture/main'),('CAs','gesture/stress')]:
        f=W/j/'account.json';v=get(f)
        row(f,key,j,v['worlds'],v['steps'],v['predator_opportunities'],v['consumers'])
    for key,j in [('CC','interference/main'),('CCs','interference/stress'),('CE','retention/main'),('CEs','retention/stress')]:
        f=W/j/'audit.json';v=get(f)
        row(f,key,j,v['worlds'],v['steps'],v['opportunities'],v.get('consumers',v.get('breeders')))
    for key,j in [('CH','evasion/main'),('CHs','evasion/stress')]:
        f=W/j/'checks.json';v=get(f)
        row(f,key,j,v['worlds'],v['updates']*v['worlds'],v['contacts'],v['breeder_exposure'])
    f=W/'pedigrees/panel/summary.json';v=get(f)
    row(f,'BU','pedigrees/panel',v['n'],v['updates'],v['trials'])
    f=W/'orientation/masked/audit.json';v=get(f)
    row(f,'CJ','orientation/masked',v['worlds'],v['updates'],v['predator_turns'],v['consumers'])
    for key,j in [('CM2','thin'),('CM3','interval'),('CM4','recurrence')]:
        f=W/'tracking'/j/'audit.json';v=get(f);d=get(f.with_name('design.json'));n=v['worlds']
        assert n==d['n']*len(d['cells'])
        row(f,key,'tracking/'+j,n,d['steps']*n,v['opportunities'])
    for k,sub in [('CQ','main'),('CQ3','pressure'),('CT','circulation')]:
        f=W/'exchange'/sub/'effort.json'
        for n,v in enumerate(get(f)):
            assert 28*v['attempted']==v['worlds']
            row(f,k+'-'+str(n+1).zfill(2),'exchange/'+sub+'/'+v['panel'],v['worlds'],v['updates'],v['opportunities'],v['adults'],'exposure')
    for name in ('precision','nested','soft','zero','controls','nosocial','nocost','wind','smoothed','norival','smaller','census'):
        f=W/'home/portable'/name/'counts.json';v=get(f)
        for k,unit in [('pre','source'),('post','recipient')]:
            g=v[k]
            assert g['steps']==(132 if k=='pre' else 264)*g['attempts']
            row(f,'BQ11-'+name+'-'+k,'home/portable/'+name,g['attempts'],g['steps'],g['turns'],g['breeders'],unit)
    dump(Z/'simulation_counts.csv',log)
    groups={}
    for k in sorted(set(a['unit'] for a in log)):
        group=[g for g in log if g['unit']==k]
        groups[k]=dict(lines=len(group),**{v:sum(g[v] for g in group) for v in ('assignments','scheduled_updates','predator_slots')})
    x=readcsv(OUT/'supported_years/runs.csv')
    other=dict(replacement_histories=len(x),replacements=sum(int(z['updates']) for z in x),adults=sum(int(z['work']) for z in x))
    assert (len(x),other['replacements'],other['adults'])==(640,2037826560,298725301448),other
    print(groups,other)
    put(Z/'census.json',dict(note='Closed subset. Count scheduled assignments, including zero after extinction. Reused keys and controls are not new independent evidence. Never add recipients or source segments to the full histories.',panels=groups,years=other,
         source=sha(Z/'simulation_counts.csv')))
def sources():
    from traits_io import verify
    n=verify_raw();m=verify()
    files=[];seen=set()
    for p in INPUT.rglob('*'):
        if p.is_file():
            assert not p.is_symlink() and p.resolve().is_relative_to(INPUT)
            rel=p.relative_to(ROOT).as_posix()
            files.append(dict(path=rel,size=p.stat().st_size,sha256=sha(p)))
    dump(Z/'input_all.csv',sorted(files,key=lambda r:r['path']))
    items=[];archives=[];current={}
    for f in sorted((ROOT/'protocol').glob('*.zip')):
        manifest=get(f.with_suffix('.json'))
        assert sha(f)==manifest['zip_sha256']
        with zipfile.ZipFile(f) as z:
            assert z.testzip() is None and set(z.namelist())==set(manifest['files'])
            for name,digest in manifest['files'].items():
                if hashlib.sha256(z.read(name)).hexdigest()!=digest:raise ValueError((f,name))
                p=ROOT/name
                if not p.is_file():actual=''
                else:
                    if name not in current:current[name]=sha(p)
                    actual=current[name]
                items.append(dict(archive=f.name,file=name,hash_pin=digest,current=actual,same=int(actual==digest)))
        archives.append(dict(archive=f.name,locked=manifest['locked'],sha256=sha(f),files=len(manifest['files'])))
    dump(Z/'pins.csv',items);dump(Z/'archives.csv',archives)
    print('locks',len(archives),len(items),sum(q['same'] for q in items),'sources',len(files),n,m)
    catalogue=dict(files=len(files),general=n,traits=m,articles=len(get(INPUT/'literature/references.json')),
           protocols=len(list((ROOT/'protocol').glob('*.md'))),packages=len(archives),frozen_files=len(items),
           unchanged=sum(q['same'] for q in items),metadata=sha(Z/'input_all.csv'))
    put(Z/'input_check.json',catalogue)
if __name__=='__main__':census();sources()
