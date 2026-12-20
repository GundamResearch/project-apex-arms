"""Rescan solver identities and recompute four-way decisions and work ratios from stored histories."""
import sys, math, gzip, re, hashlib, itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
MR=RES/'multirate';CP=RES/'compliance';P=RES/'power'
A=('box','disk');B=('published','local')
fb=np.load(RES/'feedback/reference.npz')
drv=np.concatenate(([1.05972657067207376,4.,.04,.05,.024,.1],fb['weights'],fb['bins'].ravel())).astype('<f8').tobytes()
def near(x,y,atol=1e-8):
    assert math.isclose(float(x),float(y),abs_tol=atol,rel_tol=2e-11),(x,y)
def dig(raw):return hashlib.sha256(raw).hexdigest()
def trace(id,ground,ctrl,key):
    p=ROOT/id
    assert p.name==f'{key}_P00_{ground}_local'
    a=p.parent.parent
    return p if ctrl=='S4' else (RES/'feedback_cross/ode' if a.name=='factorial' else a/'G19')/p.name
def check_time(partial=False):
    protocol=readj(MR/'protocol.json')
    keys=protocol['specimens']
    assert sha(RES/'feedback/reference.npz')==protocol['reference']
    exes={a:sha(ROOT/'third_party'/a) for a in protocol['executables']}
    assert len(exes)==4 and exes==protocol['executables']
    sets=[(MR,False,dict(models=keys,controls=['S4','G19'],step_us=u)) for u in [100,50,25]]
    prof=readj(CP/'protocol.json')
    assert prof['exes']==exes and prof['origin']==sha(MR/'protocol.json') and prof['source']==sha(ROOT/'src/multirate.py')
    if not partial:
        for st in prof['continuations']:
            eq=st['held']=='spring_damping'
            m=st['step_us']*1e-6
            near(st['erp']/(m*st['cfm']),2.e13 if eq else 2.e9/m)
            near((1-st['erp'])/st['cfm'],8.e9)
            sets.append((CP/('equivalent' if eq else 'constant'),eq,st))
    runs={};ntr=0;frames=0;fbcount=0;maxerr=0.;histo={}
    for base,elastic,s in sets:
        u=s['step_us']
        for k,c,g,v in itertools.product(s['models'],s['controls'],A,B):
            ident=(base,k,c,u,g,v)
            assert ident not in runs
            r=base/'runs'/f'{k}_{c}_{g}_{v}_{u}'
            a=readj(r/'meta.json')
            assert (a['key'],a['control'],a['us'],a['contact'],a['mode'])==ident[1:]
            d=ROOT/a['initial'];assert d.name==f'{k}_P00_{g}_{v}'
            x=gzip.decompress((d/'configuration.xml.gz').read_bytes())
            if elastic:
                x=x.replace(b' ERP="0.2"',b' SpringConstant="20000000000000"').replace(b' CFM="1e-10"',b' DampingConstant="8000000000"')
            dt=u/1e6
            if u!=100:x=re.sub(rb' IntegrationStepSize="[^"]+"',(' IntegrationStepSize="%.17g"'%dt).encode(),x)
            assert dig(x)==a['config'] and dig(exes[f'multirate_{g}_{v}.exe'].encode()+x+(drv if c=='G19' else b''))==a['fingerprint'],r
            n=int(a['steps']);near(a['time_s'],n*dt,1.e-7)
            near(a['mean_mps'],a['travel_m']/a['time_s'])
            peak=max(a['peak%d'%i] for i in range(6))
            near(peak,a['peak'])
            complete=a['time_s']>=10-.02*dt and not a['invalid'] and b'Failed' not in (r/'solver.log').read_bytes()
            speed=5.56*.97<=a['mean_mps']<=5.56*1.03
            stable=a['min_z']>=2 and a['min_vx']>0 and a['max_sin_pitch']<.38 and a['max_abs_y']<=1.05
            assert a['complete']==complete and a['upright']==stable and a['speed_ok']==speed
            assert a['passed']==(complete and speed and stable and not (a['route'] or a['nonconv']) and peak<=100)
            if c=='G19':
                info=readj(r/'feedback.json');fbcount+=1
                assert info['lag_updates']==25 and info['updates']==math.ceil(n*u/2000)
                assert info['max_abs_delta']<=.1+1e-10
            if v=='local':
                with np.load(r/'sample.npz') as z:
                    time0=z['time'];ntr+=1;frames+=len(time0)
                    assert len(time0)==math.ceil(n*u/5000)
                    assert np.allclose(time0,np.arange(len(time0))*.005+dt,rtol=0,atol=1.e-7)
                    assert np.isfinite(z['trunk']).all() and np.isfinite(z['grf']).all()
                    assert np.abs(z['stress']).max()<=peak+1e-6
                    if u==100:
                        with np.load(trace(a['initial'],g,c,k)/'trace.npz') as q:
                            body=q['states'][:,list(q['bodies']).index('Trunk'),:3]
                            maxerr=max(maxerr,float(np.abs(z['trunk']-body).max()))
                            for key in ['time','stress','grf']:assert np.array_equal(z[key],q[key])
                    histo[ident]=(time0,z['trunk'])
            runs[ident]=a
    assert maxerr==0
    groups=readtab(MR/'groups.csv')
    if not partial:groups+=readtab(CP/'paired.csv')
    assert len(groups)==(48 if partial else 118)
    dt_count=0
    for r in groups:
        k,c,u=r['key'],r['control'],float(r['us'])
        b=MR if r.get('source','multirate')=='multirate' else CP/('equivalent' if r['condition']=='elastic' else 'constant')
        parts=[runs[b,k,c,u,g,v] for g in A for v in B]
        assert len({p['config'] for p in parts})==1
        assert all(p['passed'] for p in parts)==(r['qualified']=='True')
        assert all(p['complete'] and p['upright'] and not p['route'] for p in parts)==(r['complete']=='True')
        near(r['max_MPa'],max(p['peak'] for p in parts))
        near(r['elapsed_s'],min(p['time_s'] for p in parts))
        for g,p in zip(A,parts[1::2]):near(r[g+'_speed'],p['mean_mps'])
    if not partial:
        for h in readtab(CP/'halving.csv'):
            def sel(u):
                b=MR if u==100 or (u>=25 and h['condition']=='fixed') else CP/('equivalent' if h['condition']=='elastic' else 'constant')
                return histo[b,h['key'],h['control'],u,h['contact'],'local']
            x,a=sel(float(h['coarse_us']));y,b=sel(float(h['fine_us']))
            keep=(x>=y.min())&(x<=y.max());x=x[keep]
            j=np.searchsorted(y,x).clip(1,len(y)-1)
            t=((x-y[j-1])/(y[j]-y[j-1]))[:,None]
            norm=np.sqrt(((a[keep]-(t*b[j]+(1-t)*b[j-1]))**2).sum(1))
            near(h['overlap'],x[-1])
            for second in (1,2,4,8,10):
                field=h['mm'+str(second)]
                if x[-1]<second-.006:assert not field
                else:near(field,1000*max(norm[x<=second+1.e-5]),1.e-6)
            if norm.max()>.1:near(h['first_10cm_s'],x[np.argmax(norm>.1)])
            else:assert not h['first_10cm_s']
            dt_count+=1
        assert dt_count==100
    return dict(solves=len(runs),groups=len(groups),closed=fbcount,traces=ntr,frames=frames,drift_pairs=dt_count,
        base_error=maxerr,steps=int(sum(a['steps'] for a in runs.values())))
def costs():
    pl=readj(P/'protocol.json');assert sha(ROOT/'src/power_probe.h')==pl['implementation']
    for exe,h in pl['binary'].items():assert sha(ROOT/'third_party'/exe)==h
    W={};e=steps=samples=0
    for k,c,g in pl['schedule']:
        name=f'{k}_{c}_{g}';base=P/'runs'/name;out=readj(base/'report.json')
        ref=ROOT/out['ref'];A0=readj(MR/'runs'/(name+'_local_100')/'meta.json')
        assert ref==trace(A0['initial'],g,c,k)
        data=gzip.decompress((ROOT/A0['initial']/'configuration.xml.gz').read_bytes())
        assert dig(data+(drv if c=='G19' else b'')+pl['binary']['power_'+g+'.exe'].encode()+sha(ref/'trace.npz').encode()+sha(ROOT/'src/power_account.py').encode())==out['sig']
        trial=out['summary']
        for col in ['time_s','steps','travel_m','mechanical_J','metabolic_J','mass_kg']:near(trial[col],A0[col])
        tab=readtab(base/'actuators.csv')
        assert len(tab)==len(set(x['muscle'] for x in tab))==78
        for v in tab:
            assert float(v['pos_J'])>=0 and float(v['neg_J'])<=0
            near(v['gross_J'],float(v['pos_J'])-float(v['neg_J']),1.e-5)
            near(v['net_J'],float(v['pos_J'])+float(v['neg_J']),1.e-5)
        net=math.fsum(float(r['pos_J'])+float(r['neg_J']) for r in tab)
        e=max(e,abs(net-trial['mechanical_J']));steps+=int(trial['steps'])
        near(net,trial['mechanical_J'],1.e-5)
        with np.load(base/'history.npz') as d,np.load(ref/'trace.npz') as z:
            a=d['history'];x=d['x'];names=list(d['names'])
            samples+=len(x)
            assert np.array_equal(x,z['states'][:,list(z['bodies']).index('Trunk'),0])
            assert np.array_equal(a[:,[1,4]],z['energy']) and np.array_equal(a[:,0],z['time'])
            for tag,l,h in [('full',0,None),('early',0,400),('interior',200,1800)]:
                if h is None:
                    if not (all(A0[q] for q in ['complete','matched','upright']) and not A0['nonconv'] and not A0['route']):continue
                    J={n:math.fsum(float(r[n]) for r in tab) for n in names[1:]}
                    dist=trial['travel_m'];tt=trial['time_s']
                else:
                    if len(x)<=h:continue
                    J=dict(zip(names,a[h]-a[l]));dist=x[h]-x[l];tt=J['time_s']
                norm=dist*trial['mass_kg']
                W[k,c,g,tag]=dict(v=dist/tt,seconds=tt,m=dist,net=J['net_J']/norm,positive=J['pos_J']/norm,negative=J['neg_J']/norm,
                    metabolic=J['metabolic_J']/norm,gross=J['gross_J']/norm,contractile_positive=J['ce_pos_J']/norm,
                    rms_activation=math.sqrt(J['activation2_s']/(tt*78)))
    rows=readtab(P/'windows.csv');assert len(rows)==len(W)
    for w in rows:
        d=W[w['key'],w['control'],w['contact'],w['window']]
        for field,val in d.items():near(val,w[field])
    pairs=readtab(P/'paired.csv')
    expected={(k,c,t) for k,c,g,t in W if all((a,c,m,t) in W for a in (k,'Stan-H0') for m in A)}
    for a in pairs:
        k,c,t=a['key'],a['control'],a['window'];expected.remove((k,c,t))
        for label in list(a)[3:]:
            g,field=label.split('_',1)
            near(a[label],W[k,c,g,t][field]/W['Stan-H0',c,g,t][field]-1,1.e-10)
    assert not expected
    return dict(solves=len(pl['schedule']),windows=len(W),comparisons=len(pairs),max_work_gap_J=e,steps=steps,frames=samples)
if __name__=='__main__':
    part='--partial' in sys.argv
    o=dict(partial=part,timing=check_time(part),power=costs());print(o)
    writej(LOG/('time_interim.json' if part else 'time_checks.json'),o)
