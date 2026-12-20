"""Frozen controls. Preserve native values, join retries by the exact source ID, no retuning."""
from box_review import *
import warning_index as wi, launch, box_other
from scipy.spatial.transform import Rotation
from collections import defaultdict
A=OUT/'analysis';A.mkdir(exist_ok=True,parents=True);B=OUT/'replay'
t=lambda a:a in (True,'True')
def rep(source):
    s=source
    if '/repeat/'in s:
        return s.replace('/repeat/S4/','/ode/').replace('/repeat/G19/','/G19/')
    if s.startswith('power/'):return s.replace('power/runs/','multirate/runs/')+'_local_100'
    if s.startswith('footprint/'):return s.replace('footprint/trials/','world/hinge/')
    return s
def trace_map(test=False):
    a=readtab(OUT/'prior.csv')
    flags={Path(r['source']).parent.as_posix():r for r in a if int(r['lcp'])}
    known={k['origin']:p for p in ['main','earlier','extra']for k in (box_other.plan('extra')if p=='extra'else index(p))}
    rows=[]
    for src,r in flags.items():
        k=rep(src);ref=flags[k]
        assert k in known
        if src!=k:
            raw=lambda x:wi.pat.findall((RES/x/'solver.log').read_bytes())
            assert raw(src)==raw(k)
            if src.startswith('footprint/'):
                f,g=(readj(RES/u/'audit.json')for u in [src,k]);assert f['xml']==g['xml'] and f['steps']==g['steps']
            elif src.startswith('power/'):
                f,g=readj(RES/src/'report.json')['summary'],readj(RES/k/'meta.json')
                for col in ['steps','travel_m','time_s','mechanical_J','metabolic_J']:assert f[col]==g[col],(src,col)
            else:
                f,g=(readj(RES/u/'meta.json')for u in [src,k]);f=f.get('summary',f);g=g.get('summary',g)
                for col in ['steps','travel_m','time_s','mechanical_J','metabolic_J']:assert f[col]==g[col],(src,col)
        p=B/k/'meta.json'
        row=dict(study=r['study'],source=src,canonical=k,phase=known[k],alias=src!=k,warnings=int(r['lcp']),first=r['first'],input_log=r['sha256'])
        if not test:
            x=readj(p)
            assert ref['sha256']==x['initial_log'] and x['first_check'] and x['first']==float(r['first'])
            row.update(steps=int(x['steps']),old_steps=x['old_steps'],events=x['repairs'],before=x['before'],after=x['after'],free=x['freeerr'],
                  peak=x['peak_MPa'],previous=x['old_peak'],summary=p.relative_to(RES).as_posix())
        rows.append(row)
    assert set(known)=={r['canonical'] for r in rows}
    assert len(known)==5588 and len(rows)==5644
    print('mapping',len(rows),len(known),sum(r['warnings']for r in rows),flush=True)
    if test:return
    table(A/'warning_links.csv',rows)
    out=[]
    for label in sorted({r['study'] for r in rows}):
        g=[r for r in rows if r['study']==label]
        s=[r for r in g if not r['alias']]
        out.append(dict(study=label,files=len(g),replayed=len(s),aliases=len(g)-len(s),
           logged=sum(r['warnings']for r in g),unique_events=sum(r['warnings']for r in s),retried=sum(r['events']for r in s),
           old_steps=sum(r['old_steps']for r in s),steps=sum(r['steps']for r in s),after=max([r['after']for r in s] or [0]),
           flipped_finish=sum((r['steps']>=100000)!=(r['old_steps']>=100000)for r in s if label not in ('multirate','compliance'))))
    table(A/'coverage.csv',out)
    s=[r for r in rows if not r['alias']]
    v=dict(replayed=len(s),aliases=len(rows)-len(s),warnings=sum(r['warnings']for r in rows),unique_events=sum(r['warnings']for r in s),
        retried=sum(r['events']for r in s),steps=sum(r['steps']for r in s),previous_steps=sum(r['old_steps']for r in s),
        before=max(r['before']for r in s),after=max(r['after']for r in s),free=max(r['free']for r in s))
    writej(A/'coverage.json',v);print(v,flush=True)
def pose(k,r):
    a=readj(B/k/'meta.json')
    with np.load(B/k/'trace.npz')as m:
        tr=m['states'][:,list(m['bodies']).index('Trunk')];time=m['time']
    R=Rotation.from_quat(tr[:,3:7],scalar_first=True).as_matrix()
    y=R@launch.initial(r['key'],r['arm'])[6][0][1]
    angle=np.degrees(np.arctan2(np.hypot(y[:,0],y[:,2]),y[:,1]))
    bad=(angle>20)|(abs(tr[:,1])>1.05)|(tr[:,2]<2)|(tr[:,7]<=0)|(abs(R[:,2,0])>=.38)
    return time[bad][0] if bad.any()else a['time_s']
def control():
    fb.set_reference()
    lookup={r['origin']for r in box_other.plan('extra')}
    summary=[];pairout=[];detail=[];db=[];fixed=defaultdict(dict)
    native=readtab(RES/'hip/comparison_paired.csv')
    for st in ['launch','attitude','hip']:
        rows=readtab(RES/st/('runs.csv'if st=='launch'else'check.csv'))
        items=[]
        for r in rows:
            label=r.get('trial',r.get('id'))
            orig=st+'/check/'+label
            before=float(r.get('simulated',r.get('time_s')))
            mode=r.get('mode','full'if t(r.get('on'))else'off')
            previous=float(r['pose_time']);m=readj(B/orig/'meta.json') if orig in lookup else None
            p=pose(orig,r)if m else previous
            n=dict(study=st,source=orig,num=int(r['num']),key=r['key'],arm=r['arm'],wrap=r['wrap'],control=r.get('control',''),mode=mode,contact=r['contact'],
               flagged=bool(m),pre_time=before,old_pose=previous,old_peak=float(r['peak']),time=m['time_s'] if m else before,posture=p,
               complete=m['completed'] if m else t(r['complete']),peak=m['peak_MPa']if m else float(r['peak']))
            items.append(n)
            if st!='launch':
                tag=(st,r['arm'],r['wrap'],mode,int(r['num']),r['key'])
                fixed[tag][r['contact']]=n
        db.extend(items)
        summary.append(dict(branch=st,n=len(items),flagged=sum(v['flagged']for v in items),complete=sum(v['complete']for v in items),
            max_time=max(v['time'] for v in items),max_pose=max(v['posture']for v in items),median_time=np.median([v['time']for v in items]),
            median_pose=np.median([v['posture']for v in items]),max_pose_change=max(abs(q['posture']-q['old_pose'])for q in items)))
    for info in native:
        st,arm,wrap,c=[info[i] for i in ['branch','arm','wrap','compare']]
        items=[]
        for tag,group in sorted(fixed.items()):
            if tag[:4]!=(st,arm,wrap,'full'):continue
            other=fixed[tuple([st,arm,wrap,c,*tag[4:]])]
            assert set(other)==set(group)=={'box','disk'}
            m=dict(branch=st,arm=arm,wrap=wrap,compare=c,num=tag[4],key=tag[5])
            for field in ['old_pose','posture']:
                here=min(v[field] for v in group.values())
                there=min(v[field] for v in other.values())
                m.update({field+'_delta':here-there,field+'_on':here,field+'_off':there})
            items.append(m)
        assert len(items)==int(info['n'])==32
        detail.extend(items)
        g=np.array([x['posture_delta']for x in items])
        assert abs(np.median([x['old_pose_delta']for x in items])-float(info['gain']))<1.e-10
        pairout.append(dict(branch=st,arm=arm,wrap=wrap,compare=c,old_gain=float(info['gain']),gain=np.median(g),q25=np.quantile(g,.25),
          q75=np.quantile(g,.75),longer=(g>1.e-8).sum(),shorter=(g< -1.e-8).sum(),max_pose=max(x['posture_on']for x in items)))
    for k,x in [('control',db),('control_pairs',detail),('control_gain',pairout),('control_summary',summary)]:table(A/(k+'.csv'),x)
    print('control',summary,flush=True)

def rates():
    base=readtab(RES/'multirate/groups.csv')
    paired=readtab(RES/'compliance/paired.csv')
    seen=set();out=[]
    for panel,items in [('rate',base),('compliance',paired)]:
        for a in items:
            c,k,us=a['control'],a['key'],a['us']
            policy=a.get('condition','fixed')
            folder='multirate'if a.get('source','multirate')=='multirate'else'compliance/'+('constant'if policy=='fixed'else'equivalent')
            hits=[];orig=[];cases=[]
            for g,frame in itertools.product(('box','disk'),('published','local')):
                path=f'{folder}/runs/{k}_{c}_{g}_{frame}_{us}'
                y=readj(RES/path/'meta.json')
                orig.append(y)
                if (B/path/'meta.json').is_file():
                    m=readj(B/path/'meta.json');hits.append(path);seen.add(path)
                    assert m['xml']==y['config']and g=='box'
                    cases.append(dict(peak=m['peak_MPa'],time_s=m['time_s'],complete=m['completed'],upright=m['upright'],passed=m['qualified'],
                         mean_mps=m['mean_mps'],route=m['route_samples'],travel_m=m['travel_m']))
                else:cases.append(y)
            assert t(a['qualified'])==all(y['passed']for y in orig) and float(a['max_MPa'])==max(v['peak']for v in orig)
            assert all(abs(q['travel_m']-r['travel_m'])<1.e-8 for q,r in [cases[:2],cases[2:]] if q['complete'] and r['complete'])
            out.append(dict(panel=panel,condition=policy,control=c,key=k,us=us,flagged=len(hits),old=t(a['qualified']),old_peak=float(a['max_MPa']),
                passed=all(y['passed']for y in cases),peak=max(y['peak']for y in cases),end_s=min(y['time_s']for y in cases),
                box_speed=cases[1]['mean_mps'],disk_speed=cases[3]['mean_mps']))
    assert len(seen)==100,len(seen)
    table(A/'rates.csv',out)
    groups=[]
    for p,q,c in [('rate','fixed','both')]+list(itertools.product(['compliance'],['fixed','elastic'],['S4','G19'])):
        matching=[v for v in out if v['panel']==p and v['condition']==q and (v['control']==c or c=='both')]
        for u in sorted({v['us']for v in matching},key=float,reverse=True):
            g=[v for v in matching if v['us']==u]
            groups.append(dict(panel=p,condition=q,control=c,us=u,n=len(g),old=sum(v['old']for v in g),new=sum(v['passed']for v in g),
                gain=sum(v['passed']and not v['old']for v in g),loss=sum(v['old']and not v['passed']for v in g),
                survived=' '.join(r['key']+'_'+r['control']for r in g if r['passed'])))
    table(A/'rate_summary.csv',groups)
    print('rates',len(seen),[(r['us'],r['new'])for r in groups])
def early():
    data=readtab(RES/'challenges/runs.csv');out=[]
    pairs=readtab(RES/'challenges/paired.csv')
    for i,a in enumerate(pairs):
        items=data[2*i:2*i+2];both=[];flag=False
        for q in items:
            p=B/'challenges/ode'/q['tag']/'meta.json'
            if p.exists():
                r=readj(p);flag=True
                both.append((r['structural'],r['peak_MPa'],r['completed'],r['time_s']))
            else:both.append((t(q['pass']),float(q['peak_MPa']),t(q['completed']),float(q['time_s'])))
        out.append(dict(test=a['test'],animal=a['animal'],flagged=flag,old=t(a['pass_both']),now=all(q[0]for q in both),
           completed=all(q[2]for q in both),time_s=min(q[3]for q in both),peak=max(q[1]for q in both)))
    table(A/'challenges.csv',out)
    print('early',len(pairs),sum(v['old']for v in out),sum(v['now']for v in out))
    # Separate diagnostic of fixed short- and long-duration inputs; do not retrospectively select a new cohort.
    groups=defaultdict(list)
    for item in readtab(OUT/'earlier.csv'):
        src=item['origin']
        r=readj(RES/src/'meta.json');r=r.get('summary',r)
        assert abs(float(item['old_peak'])-r['peak_MPa'])<1.e-9
        changed=t(item['structural']);old=r['completed'] and r['upright'] and r['peak_MPa']<=100. and not r['route_samples']
        groups[src.rsplit('/',1)[0]].append(dict(original=old,retry=changed,previous=r['completed'],complete=t(item['completed']),
             steps=int(float(item['steps'])),events=int(item['repairs'])))
    sums=[]
    for k,vals in sorted(groups.items()):
        sums.append(dict(group=k,n=len(vals),**{f:sum(int(q[f])for q in vals) for f in vals[0]},
          gained=sum(q['retry']and not q['original']for q in vals),lost=sum(q['original']and not q['retry'] for q in vals)))
    table(A/'early_diagnostics.csv',sums)
def free():
    rows=[]
    for st in ['world','couple']:
        for mode in ['free','hinge']:
            for a in readtab(RES/st/(mode+'.csv')):
                path=st+'/'+mode+'/'+'_'.join(a[k]for k in ('key','control','contact'))
                flag=(B/path/'meta.json').exists();z=readj(RES/path/'audit.json')
                q=readj(B/path/'meta.json')if flag else z
                rows.append(dict(study=st,mode=mode,key=a['key'],control=a['control'],contact=a['contact'],flagged=flag,
                    old_time=z['time_s'],old_peak=z['peak'],time=q['time_s'],peak=q.get('peak_MPa',q.get('peak')),head=q['head_Ns'],tail=q['tail_Ns'],
                    complete=q.get('completed',q.get('complete'))))
    table(A/'release.csv',rows)
    print('release',len(rows),sum(v['complete'] for v in rows if v['mode']=='free'))
if __name__=='__main__':
    args=sys.argv[1:]or ['trace_map','control','free','rates','early']
    for n in args:
        assert n in ['trace_map','control','free','rates','early']
        globals()[n]()
