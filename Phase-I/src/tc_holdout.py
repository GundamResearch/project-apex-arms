"""Prospective, controller-stratified, held-out trial of trichannel metatarsal geometry."""
from common import *
from argparse import ArgumentParser
from scipy.stats import qmc
from fullbody import process as simulate
from monitor import Meter
from concurrent.futures import ThreadPoolExecutor,as_completed
import factorial as fx,feedback as fb,feedback_cross as fc,medulla_check as mc,trichannel_check as tc,clearance_tests as ct,path_audit as pa
import itertools, gzip
from hashlib import sha256
V=RES/'trichannel'/'verification'
OUT=RES/'tc_holdout'
SEEDS=[676111,676112,676113,676114]
MODES=['published','local']
ARMS=['box','disk']
CONTROL=['S4','G19']
def cases():
    centers=dict(traction=.85,strength=1.,clock_factor=1.,soil=1.,grade=0.,crossgrade=0.,tensor_fraction=.5)
    assert list(fx.SCALE)==list(centers)
    rows=[]
    for block,seed in enumerate(SEEDS):
        for i,v in enumerate(qmc.Sobol(7,scramble=True,seed=seed).random_base2(3)):
            for name,mu in [('P',.85),('Q',1.)]:
                kw={k:(mu if k=='traction' else centers[k])+width*(2*float(x)-1) for (k,width),x in zip(fx.SCALE.items(),v)}
                rows.append(dict(case=name+'%02d'%(8*block+i+1),arm=name,replicate=block,seed=seed,anchor=False,**kw))
    return rows
def selected():
    data=readtab(V/'validation.csv')
    assert len(data)==64 and len(set((r['key'],r['control'],r['case']) for r in data))==64
    ranks=[]
    for k in sorted(set(r['key'] for r in data)):
        q=[r for r in data if r['key']==k and r['qualified']=='True' and r['no_worsening']=='True']
        if q:ranks.append(dict(key=k,leg=k.split('-')[0],parent=k[:3]+'-'+k.split('-')[1],head=k.split('-')[1],
               valid=len(q),largest_peak=max(float(r['peak']) for r in q),passed='|'.join(r['case']+'_'+r['control'] for r in q)))
    chosen={}
    for r in sorted(ranks,key=lambda r:(-r['valid'],r['largest_peak'],r['key'])):
        r['selected']=r['head'] not in chosen
        chosen.setdefault(r['head'],r)
    if ranks:table(OUT/'ranking.csv',ranks)
    return chosen
def plan():
    OUT.mkdir(exist_ok=True)
    assert readj(V/'summary.json')['groups']==64
    chosen=selected()
    rows=cases()
    table(OUT/'cases.csv',rows)
    original=fx.panel()[0];md=mc.subjects(.5)[0]
    candidate=readj(V/'protocol.json')['choices']
    subjects={'Stan-H0':original['Stan-H0']} if chosen else {}
    for head,c in sorted(chosen.items()):
        key=c['key'];p=c['parent'];original_key='Stan-'+head
        a=np.array(candidate[key][0]);meta=candidate[key][1]
        assert sha(IN/'patterns'/(meta['bitmap_file']+'.json'))==meta['bitmap_hash']
        parent=md[p][0]
        assert np.array_equal(a[:29],parent[:29]) and a[29]==1.
        # Only the tarsus bitmap changes. The proxy on parameter 30 has no role in the exact check.
        subjects.update({original_key:original[original_key],p:md[p],key:(a,meta)})
    protocol=dict(selected=chosen,subjects=subjects,reference='Stan-H0',seeds=SEEDS,cases=sha(OUT/'cases.csv'),
        solver_modes=MODES,ground=ARMS,controls=CONTROL,n=8*len(rows)*len(subjects),primary_per_arm=32,
        nominal=sha(V/'validation.csv'),preregistration=sha(ROOT/'docs/三腔留出.md'),
        binaries={c+'_'+m:sha(ROOT/'third_party'/f'{stem}{m}.exe') for c,stem in zip(ARMS,['route_','cone_']) for m in MODES},
        feedback={str(k):v for k,v in fb.BIN.items()})
    path=OUT/'protocol.json'
    if path.exists():assert readj(path)==json.loads(json.dumps(protocol,default=pyval))
    else:
        writej(path,protocol)
        checkpoint('tc_holdout_plan',sha=sha(path),n=protocol['n'],selected=list(chosen))
    print('prospective trial',list(subjects),protocol['n'],sha(path),flush=True)
    return subjects,rows
def tag(k,c,g,m):return '_'.join([k,c,g,m])
def digest(f):return sha256(gzip.decompress((f/'configuration.xml.gz').read_bytes())).hexdigest()
def feedback_job(k,c,g,m,origin,save,trace,period):
    return (k,c,g,m,4.,.04,.05,.024,.10,save,trace,origin,period)
def first(ix,subjects,rows,n):
    op=[];active=[]
    for r in rows:
        case=r['case'];noise={k:r[k] for k in fx.SCALE}
        for k,(a,pattern) in subjects.items():
            for g,m in itertools.product(ARMS,MODES):
                id=tag(k,case,g,m)
                opts={**pattern,**noise,'solver':m,'threshold':400.,'contact_model':g}
                op.append((a,id,OUT/'ode',10.,0,opts))
                active.append(feedback_job(k,case,g,m,OUT/'ode'/id,OUT/'G19',False,fb.BASE_T*r['clock_factor']))
    v=fx.group_jobs(op,OUT/f'open{ix}.csv',n)
    assert len(set(r['tag'] for r in v))==len(op)
    lookup={r['tag']:r for r in v};xml={}
    for j,job in enumerate(active):
        k,c,g,m=job[:4];d=tag(k,c,g,m);r=lookup[d]
        assert abs(r['mass_kg']-fx.M0)<1.e-6 and abs(r['period']-job[-1])<1.e-9
        xml[d]=digest(job[-2]);assert xml[d]==xml[tag(k,c,'box','published')]
        if ix==0 and c in ('P01','Q01') and not k.startswith('Stan'):ct.XML_check(job[-2])
    w=fb.execute(active,OUT/f'closed{ix}.csv',n)
    for r in w:assert xml[r['tag']]==r['source_hash']
    fc.export(w)
    for r in w:r['pass']=r['structural']
    groups=[]
    for control,raw in [('S4',v),('G19',w)]:
        lookup={r['tag']:r for r in raw}
        order=[lookup[q[1]] for q in op]
        for i in range(0,len(order),4):
            items=order[i:i+4]
            assert [r['tag'].split('_')[2:] for r in items]==[list(x) for x in itertools.product(ARMS,MODES)]
        pairs=fx.combine(order,rows)
        for r in pairs:r.update(control=control,hash=xml[tag(r['key'],r['case'],'box','local')])
        groups.extend(pairs)
    assert len(groups)==len(subjects)*len(rows)*2
    table(OUT/f'groups{ix}.csv',groups)
    checkpoint(OUT.name+'_motion',block=ix,solves=len(op)*2,steps=int(sum(r['steps'] for r in v+w)),passed=sum(r['qualified'] for r in groups))
    return groups,int(sum(r['steps'] for r in v+w))
def repeat(item):
    ctrl,k,c,g=item
    d=tag(k,c,g,'local')
    original=OUT/'ode'/d
    parent=readj(original/'meta.json')
    path=OUT/'repeat'/ctrl
    if ctrl=='S4':
        a=np.array(parent['a']);opts=parent['options']
        v=simulate((a,d,path,10.,50,opts))
        assert digest(path/d)==digest(original)
        prev=parent['summary']
    else:
        prev=readj(OUT/'G19'/d/'meta.json')
        v=fb.run_case(feedback_job(k,c,g,'local',original,path,True,parent['summary']['period']))
        assert prev['source_hash']==v['source_hash']
    delta={q:abs(v[q]-prev[q]) for q in ['peak_MPa','travel_m','time_s','steps','mean_mps','mechanical_J']}
    for z in ['completed','upright','route_samples','invalid']:assert v[z]==prev[z]
    assert max(delta.values())<1.e-8 and v['steps']==prev['steps'],delta
    trace=path/d/'trace.npz'
    with np.load(trace) as data:
        assert data['states'].shape==(2001,21,13) and np.all(np.isfinite(data['states']))
    return dict(key=k,case=c,control=ctrl,ground=g,steps=int(v['steps']),sha=sha(trace),**{'delta_'+q:u for q,u in delta.items()})
def inspect(item):
    ctrl,k,c,g=item
    nm=tag(k,c,g,'local');dir=OUT/'repeat'/ctrl/nm
    src=OUT/'ode'/nm
    meta,byshaft,_,data=pa.audit(k+'_'+c+'_'+g+'_'+ctrl,(src,dir),48,False,True)
    a=data[data[:,10]>0];old=a[a[:,8]<=0];extra=old[:,8]-old[:,7]
    assert meta['T']==2001
    meta.update(key=k,case=c,control=ctrl,ground=g,old_worse=len(np.unique(old[extra>.005,0])),
        maximum_extra_mm=1.e3*float(max(extra)),lost_clearance=len(np.unique(a[(a[:,8]>0)&(a[:,7]<0),0])))
    return meta,byshaft
def confirm(ix,groups,n):
    todo=[(r['control'],r['key'],r['case'],g) for r in groups if r['qualified'] for g in ARMS]
    if not todo:
        for r in groups:r.update(checked=False,no_new='',old_ok='',stable=False,worst_mm='',frames_new='',frames_worse='')
        return [],[],[]
    with ThreadPoolExecutor(n) as pool:
        records=list(pool.map(repeat,todo))
    table(OUT/f'repeats{ix}.csv',records)
    with ThreadPoolExecutor(min(n,5)) as pool:
        results=list(pool.map(inspect,todo))
    byid={k:v[0] for k,v in zip(todo,results)}
    details=[v for _,a in results for v in a]
    table(OUT/f'routes{ix}.csv',list(byid.values()));table(OUT/f'shafts{ix}.csv',details)
    for r in groups:
        if r['qualified']:
            u=[byid[r['control'],r['key'],r['case'],g] for g in ARMS]
            m=sum(z['frames_with_new'] for z in u);w=sum(z['old_worse'] for z in u)
            r.update(checked=True,no_new=not m,old_ok=not w,stable=not m and not w,
                     worst_mm=max(z['maximum_extra_mm'] for z in u),frames_new=m,frames_worse=w)
        else:r.update(checked=False,no_new='',old_ok='',stable=False,worst_mm='',frames_new='',frames_worse='')
    return records,list(byid.values()),details
def aggregate(groups,steps,repeats,paths,shafts,t):
    protocol=readj(OUT/'protocol.json')
    assert len(groups)*4==protocol['n']
    assert len(repeats)==2*sum(r['qualified'] for r in groups)
    table(OUT/'paired.csv',groups)
    if repeats:
        table(OUT/'recapture.csv',repeats)
        table(OUT/'routes.csv',paths)
        table(OUT/'shafts.csv',shafts)
    metrics=[];paired=[]
    gmap={(r['control'],r['key'],r['case']):r for r in groups}
    assert len(gmap)==len(groups)
    for k,ctrl,arm in itertools.product(protocol['subjects'],CONTROL,'PQ'):
        v=[r for r in groups if (r['key'],r['control'],r['arm'])==(k,ctrl,arm)]
        assert len(v)==32 and all(r['checked']==r['qualified'] for r in v)
        q=[z for z in v if z['complete'] and z['matched']]
        row=dict(key=k,control=ctrl,arm=arm,n=len(v),comparable=len(q),motion=sum(r['qualified'] for r in v),
           stable=sum(r['stable'] for r in v),median_peak=np.median([r['peak'] for r in q]) if q else '',
           nonconv=sum(r['nonconv'] for r in v),blocks='|'.join(str(sum(r['stable'] for r in v if r['replicate']==i)) for i in range(4)))
        metrics.append(row)
        if 'TC' not in k:continue
        for ref in dict.fromkeys(['Stan-H0','Stan-'+k.split('-')[1],k[:3]+'-'+k.split('-')[1]]):
            p=[(r,gmap[ctrl,ref,r['case']]) for r in v]
            joint=[(a,b) for a,b in p if a['complete'] and b['complete'] and a['matched'] and b['matched']]
            a=dict(key=k,reference=ref,control=ctrl,arm=arm,n=len(v),both=sum(x['stable'] and y['stable'] for x,y in p),
                gain=sum(x['stable'] and not y['stable'] for x,y in p),lost=sum(not x['stable'] and y['stable'] for x,y in p),
                common=len(joint),smaller_peak=sum(x['peak']<y['peak'] for x,y in joint))
            assert row['stable']==a['both']+a['gain']
            for var in ['peak','box_cost','disk_cost']:
                d=[x[var]-y[var] for x,y in joint]
                a[var+'_lower']=sum(q<0 for q in d);a[var+'_delta']=np.median(d) if d else ''
            a['lower_both']=sum(all(x[c+'_cost']<y[c+'_cost'] for c in ARMS) for x,y in joint)
            paired.append(a)
    table(OUT/'summary.csv',metrics);table(OUT/'contrasts.csv',paired)
    s=dict(subjects=list(protocol['subjects']),primary_solves=protocol['n'],primary_steps=steps,groups=len(groups),
       qualified=sum(r['qualified'] for r in groups),stable=sum(r['stable'] for r in groups),nonconv=sum(r['nonconv'] for r in groups),
       recaptures=len(repeats),recapture_steps=sum(v['steps'] for v in repeats),route_evaluations=sum(v['n_paths'] for v in paths),
       elapsed=time.perf_counter()-t,protocol=sha(OUT/'protocol.json'))
    writej(OUT/'summary.json',s);checkpoint('tc_holdout_finished',**s)
    print(s)
def run(n,plan_only=False):
    t=time.perf_counter()
    specimens,rows=plan()
    if not specimens or plan_only:return
    fx.lens0('4');fb.set_reference()
    groups=[];steps=0;repeats=[];paths=[];shafts=[]
    with Meter('tc_holdout',1.0) as mon:
        for ix in range(4):
            mon.stage='batch_'+str(ix)
            data=[r for r in rows if r['replicate']==ix]
            z,u=first(ix,specimens,data,n)
            mon.stage='recapture_'+str(ix)
            v,l,w=confirm(ix,z,n)
            table(OUT/f'validated{ix}.csv',z)
            groups+=z;steps+=u;repeats+=v;paths+=l;shafts+=w
            checkpoint('tc_holdout_verified',block=ix,stable=sum(r['stable'] for r in z),repeats=len(v))
    aggregate(groups,steps,repeats,paths,shafts,t)
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--plan',action='store_true');p.add_argument('--threads',type=int,default=26)
    args=p.parse_args();run(args.threads,args.plan)