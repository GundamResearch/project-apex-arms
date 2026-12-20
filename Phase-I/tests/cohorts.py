"""Independent, identifier-based verification of nominal and held-out assembly sequences.
Read records directly from each solver directory. Reject orphan rows, duplicate/missing trials
and any inconsistent tuple of specimen, control, perturbation, friction law and projection.
"""
import sys,random,math,itertools,gzip
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
from scipy.stats import qmc
TRIALS={'clearance/verification':8,'assembly':40,'medulla/mid':4,'medulla/all':4,'medulla/zero':4,
    'trichannel/verification':16,'respace/validation':4,'tc_holdout':6,'respace_holdout':4,'final_cross':75,'joint_check':None}
design={'tc_holdout':(676111,4),'respace_holdout':(703501,8),'joint_check':(752111,4)}
controls={'S4':'ode','G19':'G19'}
loads=('box','disk');axes=('published','local')
def flag(x):
    assert x in ('True','False'),x
    return x=='True'
def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-9),(a,b)
def cases(base):
    if base.name not in design:return {'P00':dict(traction=.85),'Q00':dict(traction=1.)}
    spec=readj(base/'protocol.json')
    assert sha(base/'cases.csv')==(spec.get('cases') or spec.get('samples'))
    s,n=design[base.name]
    assert spec['seeds']==list(range(s,s+n))
    study={'tc_holdout':'三腔留出.md','respace_holdout':'正净空留出.md','joint_check':'综合检验.md'}[base.name]
    assert sha(ROOT/'docs'/study)==spec.get('criteria',spec.get('preregistration'))
    data=readtab(base/'cases.csv')
    assert len(data)==16*n
    cases={r['case']:r for r in data}
    for b in range(n):
        noise=qmc.Sobol(7,scramble=True,seed=s+b).random_base2(3)
        for i,u in enumerate(noise):
            for c,mu in [('P',.85),('Q',1.)]:
                id=c+f'{b*8+i+1:02d}';r=cases[id];assert int(r['seed'])==s+b and r['arm']==c
                params=np.array([mu,1.,1.,1.,0.,0.,.5])+np.array([.025,.005,.002,.02,.005,.005,.25])*(2.*u-1.)
                tags=['traction','strength','clock_factor','soil','grade','crossgrade','tensor_fraction']
                for tag,ideal in zip(tags,params):close(ideal,r[tag])
                cases[id]=dict(zip(tags,params))
    return cases
def verify(path,tag,arm,ff,axis,cs,rev=None):
    src=readj(path/'meta.json');z=src.get('summary',src)
    assert z['tag']==tag and path.name==tag
    if arm=='S4':
        a=src['options']
        assert a['contact_model']==ff and a['solver']==axis and a['threshold']==400.
        for k,val in cs.items():close(a[k],val)
        raw=gzip.decompress((path/'configuration.xml.gz').read_bytes())
        xml=hashlib.sha256(raw).hexdigest()
        assert z['step']==1.e-4 and z['target_s']==10.
    else:
        assert (z['kp'],z['kd'],z['delay'],z['time_constant'],z['limit'])==(4.,.04,.05,.024,.1)
        assert (z['contact'],z['mode'])==(ff,axis) and z['lag_updates']==25
        xml=z['source_hash']
    if rev is not None:assert xml==rev,tag
    invalid=int(z.get('cone_nonconv',z.get('nonconv',0)))
    done=z['time_s']>=9.999998 and not z['invalid'] and b'Failed' not in (path/'solver.log').read_bytes()
    upright=z['min_z']>=2 and z['min_vx']>0 and z['max_sin_pitch']<.38 and z['max_abs_y']<=1.05
    assert z['completed']==done and z['upright']==upright
    close(z['mean_mps'],z['travel_m']/z['time_s'])
    close(z['mass_kg'],7206.495718438044)
    close(z['time_s'],z['steps']*1.e-4)
    p=max(z['peak'+str(i)] for i in range(6))
    close(p,z['peak_MPa'])
    return z,xml,p,bool(done and upright and not z['route_samples'] and not invalid),invalid
def inspect(folder):
    base=RES/folder;hold=folder in design or folder=='final_cross'
    t0=time.perf_counter()
    rows=readtab(base/('paired.csv' if hold else 'validation.csv'))
    keys=set(r['key'] for r in rows);scenarios=cases(base)
    if folder=='joint_check':
        assert keys=={'Stan-H0',*readj(base/'selection.json')['selected']}
    else:assert len(keys)==TRIALS[folder]
    if folder=='final_cross':
        s=readj(base/'protocol.json')
        assert s['code']==sha(base/'aliases.csv') and s['rules']==sha(ROOT/'docs/末轮装配.md')
        aliases=readtab(base/'aliases.csv')
        assert len(aliases)==140 and len(s['heads'])==28 and len(s['aliases'])==140
        idx={r['key']:r for r in aliases}
        for r in aliases:
            dest=idx[s['aliases'][r['key']]]
            assert dest['leg']==r['leg'] and dest['key'] in keys
            for arm in ('p','q'):assert dest['hash_'+arm]==r['hash_'+arm]
    trials={(r['key'],r['case'],r['control']):r for r in rows}
    assert len(trials)==len(rows) and set(trials)==set(itertools.product(keys,scenarios,controls))
    if hold:assert keys==set(readj(base/'protocol.json')['subjects'])
    for folder1 in controls.values():
        exp={'_'.join(item) for item in itertools.product(keys,scenarios,loads,axes)}
        assert {f.name for f in (base/folder1).iterdir() if f.is_dir()}==exp
    slots=list(itertools.product(keys,scenarios));random.Random(315502).shuffle(slots)
    main_steps=hit=stable=exact=steps=nr=paths=bad=0
    routes=readtab(base/'routes.csv') if (base/'routes.csv').exists() else []
    tracks={r['animal']:r for r in routes}
    assert len(routes)==len(tracks)
    repeats=readtab(base/'recapture.csv') if hold and (base/'recapture.csv').exists() else []
    captures={(r['key'],r['case'],r['control'],r['ground']):r for r in repeats}
    seen=set()
    for k,case in slots:
        xml=None
        for mode,sub in controls.items():
            row=trials[k,case,mode]
            peak=0.;done=fast=True;new=lost=old=nc=0
            for g in loads:
                legal=True;speed=True
                for axis in axes:
                    name='_'.join((k,case,g,axis))
                    rec,xml,p,v,e=verify(base/sub/name,name,mode,g,axis,scenarios[case],xml)
                    nc+=e;close(p,row[g+'_'+axis])
                    peak=max(peak,p);main_steps+=int(rec['steps'])
                    if not v:legal=False
                    if abs(rec['mean_mps']/5.56-1)>.03:speed=False
                cost=rec['mechanical_J']/rec['mass_kg']/max(.01,rec['travel_m'])
                close(cost,row[g+'_cost']);close(rec['mean_mps'],row[g+'_speed'])
                assert legal==flag(row[g+'_valid']) and speed==flag(row[g+'_matched'])
                done=done and legal;fast=fast and speed
                if not hold or flag(row['qualified']):
                    track='_'.join((k,case,g,mode));seen.add(track);a=tracks[track]
                    path=ROOT/a['source'];assert path.name==name
                    assert sha(path/'trace.npz')==a['sha']
                    assert int(a['n_paths'])==78*int(a['T'])
                    paths+=int(a['n_paths'])
                    new+=int(a['frames_with_new'])
                    lost+=int(a['lost_clearance' if hold else 'lost_positive_clearance_frames'])
                    old+=int(a['old_worse' if hold else 'old_deeper_5mm_frames'])
                    if hold:
                        assert path==base/'repeat'/mode/name
                        rep,_,_,_,_=verify(path,name,mode,g,axis,scenarios[case],xml)
                        for f in ['peak_MPa','steps','time_s','mechanical_J','metabolic_J','travel_m']:close(rep[f],rec[f])
                        c=captures[k,case,mode,g]
                        assert c['sha']==a['sha'] and int(c['steps'])==int(rep['steps'])
                        nr+=1;steps+=int(c['steps'])
            if hold:assert row['hash']==xml
            close(peak,row['peak']);assert done==flag(row['complete']) and fast==flag(row['matched'])
            assert nc==int(row['nonconv']);bad+=nc
            passed=done and fast and peak<=100
            assert flag(row['qualified'])==passed
            hit+=int(passed)
            clean=passed and not (new or old)
            perfect=clean and not lost
            stable+=int(clean);exact+=int(perfect)
            if hold:
                assert flag(row['checked'])==passed and flag(row['stable'])==clean
            else:
                assert flag(row['no_new'])==(done and not new) and flag(row['no_worsening'])==(done and not new and not old)
            if 'strict' in row:assert flag(row['strict'])==perfect
    assert set(tracks)==seen and nr==len(captures)==len(repeats)
    if hold:
        s=readj(base/'summary.json')
        for a,b in [('primary_steps',main_steps),('primary_solves',4*len(rows)),('groups',len(rows)),('recaptures',nr),('recapture_steps',steps),
                    ('route_evaluations',paths),('qualified',hit),('stable',stable),('nonconv',bad)]:assert s[a]==b,(a,b,s[a])
        if 'strict' in s:assert s['strict']==exact
        assert s['protocol']==sha(base/'protocol.json')
    return dict(folder=folder,groups=len(rows),primary=4*len(rows),steps=main_steps,route_evaluations=paths,
           repeated=nr,repeat_steps=steps,qualified=hit,stable=stable,strict=exact,nonconv=bad,sec=time.perf_counter()-t0)
def main():
    groups=[]
    for study in TRIALS:
        if '--partial' in sys.argv and (study in design or study=='final_cross') and not (RES/study/'summary.json').exists():continue
        if study=='joint_check' and readj(RES/study/'summary.json')['primary_solves']==0:
            assert not readj(RES/study/'selection.json')['selected']
            groups.append(dict(folder=study,primary=0,repeated=0));continue
        d=inspect(study)
        groups.append(d);print(d,flush=True)
    complete=len(groups)==len(TRIALS)
    writej(LOG/('cohorts.json' if complete else 'cohorts_interim.json'),dict(finished=complete,
        checked=sum(r['primary']+r['repeated'] for r in groups),cohorts=groups))
if __name__=='__main__':main()
