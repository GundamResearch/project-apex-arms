"""Reproduce PROJECT APEX paired stress counts. Python 3.9+, standard library.

Reads the exported local peak tensors, sample gaps and run flags. It does
not rerun the dynamics, refit the shapes, or validate tissue properties.
Run 'python -B -S source/check_forces.py' from the public archive.
"""
from pathlib import Path
from collections import defaultdict,Counter
from statistics import median
from math import sqrt,isclose,isfinite
from functools import lru_cache
import sys,csv,json,itertools
BASE=Path(__file__).resolve().parents[1]
DATA=BASE/'data'
CELLS=list(itertools.product(('thigh','shank'),('box','disk')))
COLUMNS=['_'.join(q) for q in CELLS]
def require(x,detail):
    if not x:raise ValueError(detail)
def same(x,y,key):
    require(isclose(float(x),float(y),rel_tol=5.e-10,abs_tol=2.e-8),(key,x,y))
def read(name):
    with (DATA/name).open('r',encoding='utf-8-sig',newline='')as stream:
        yield from csv.DictReader(stream)
def write(name,items):
    with (DATA/name).open('w',encoding='utf-8',newline='')as stream:
        c=csv.DictWriter(stream,fieldnames=list(items[0]))
        c.writeheader();c.writerows(items)
def stress(r,method):
    if method=='four':
        a,b=[float(r[k])for k in ('normal','shear')]
        y=sqrt(a*a+3*b*b)
    elif method=='six':
        a,b,c=[float(r[k])for k in ('normal','sx','sy')]
        y=sqrt(a*a+3*(b*b+c*c))
    else:
        x,y,z,a,b,c=[float(r[k])for k in ('xx','yy','zz','xy','yz','xz')]
        y=sqrt(.5*((x-y)**2+(y-z)**2+(z-x)**2)+3*(a*a+b*b+c*c))
    same(y,r['peak'],(r['body'],method,r['case']))
    if 'pruned_hi'in r:require(float(r['pruned_hi'])<y+2.e-8,'time pruning')
    return y
def collapse(rows,method):
    raw=defaultdict(dict)
    count=0;delta=0.
    for q in rows:
        src=q['body']if method=='six'else q['loads']if method=='four'else q['source']
        m=stress(q,method);delta=max(abs(m-float(q['peak'])),delta)
        key=(q.get('arm','K'),int(q.get('hz',5)),int(q.get('window',2)),src,q['body'],q['case'],q['region'],q['law'])
        shaft=int(q['shaft'])
        require(shaft not in raw[key]and m>0 and isfinite(m),(key,shaft))
        raw[key][shaft]=m;count+=1
    out={}
    for k,v in raw.items():
        require(set(v)==({2,5}if k[-2]=='thigh'else{0,3}),k)
        out[k]=max(v.values())
    return out,count,delta
def values(db,arm,hz,win,src,b,c):
    return [db.get((arm,hz,win,src,b,c,j,l))for j,l in CELLS]
def metrics(x,y):
    q=[b/a for a,b in zip(x,y)]
    low=int(max(q)<1);ab=int(max(y)<=100)
    return dict(base=max(x),test=max(y),whole=max(y)/max(x),worst=max(q),thigh=max(q[:2]),shank=max(q[2:]),
                lower=low,safe=ab,both=low*ab,**dict(zip(COLUMNS,q)))
def free_paths(n):
    out=defaultdict(list)
    file='33_paths.csv' if n==33 else str(n)+'b_paths.csv'
    for q in read(file):
        if q['arc']!='48':continue
        key=(q['arm'],q['case'],q['body'],int(q['window']))
        out[key].append((float(q['unsigned_lower']),int(q['clear']),int(q['hit_points'])))
    def result(v):
        require(len(v)==4,'two laws by two regions')
        require(all((d>0 and h==0)==bool(c)for d,c,h in v),'clearance check')
        return dict(gap=min(d for d,c,h in v),clear=int(all(c for d,c,h in v)))
    return {k:result(v)for k,v in out.items()}
def getseries(n,db,model):
    paths=free_paths(n)
    inputs=sorted({q[:5] for q in db if q[4]!='S15'})
    cases=sorted({(q[0],q[5])for q in db})
    out=[]
    for a,h,t,source,b in inputs:
        for arm,c in cases:
            if a!=arm:continue
            ref=values(db,a,h,t,'S15','S15',c)
            v=values(db,a,h,t,source,b,c)
            if None in ref or None in v:continue
            gap=paths[arm,c,b,t]
            out.append(dict(study=n,model=model,arm=a,case=c,hz=h,window=t,body=b,loads='own'if source==b else source,
                **metrics(ref,v),**gap))
    return out
def early(writefiles):
    allrows=[];errors=[];result=[]
    for n in (25,27,31):
        previous={(r['grid'],r['loads'],r['body'],r['case']):r for r in read(f'29_{n}_cases.csv')if r['span']=='1100'}
        original={(r['arm'],r['loads'],r['design'],r['case']):r for r in read(f'{n}b_pairs.csv')}
        for model,name in [('four',f'{n}b_peaks.csv'),('six',f'26_{n}_fine_peaks.csv'),('d',f'29_{n}_d_main_peaks.csv')]:
            db,total,err=collapse(read(name),model)
            errors.append(dict(file=name,method=model,peaks=total,max_MPa=err))
            new=getseries(n,db,model)
            for r in new:
                key=(r['loads'],r['body'],r['case'])
                if model=='four':
                    q=original[(r['arm'],)+key]
                    same(q['max_C'],r['test'],key);same(q['max_S'],r['base'],key)
                    same(q['worst'],r['worst'],key)
                    if r['loads']=='own':
                        if q['min_gap_test2']:same(q['min_gap_test2'],r['gap'],key)
                        same(q['clear_test2'],r['clear'],key)
                else:
                    q=previous[(model,)+key]
                    for field in ['base','test','worst','whole','lower','safe','both']+COLUMNS:same(q[field],r[field],(key,field))
            allrows+=new
    for n,model,src,b in sorted({(q['study'],q['model'],q['loads'],q['body'])for q in allrows}):
        group=[q for q in allrows if (q['study'],q['model'],q['loads'],q['body'],q['arm'])==(n,model,src,b,'K')]
        require(len(group)==32,(n,model,b,src,len(group)))
        result.append(dict(study=n,model=model,source=src,body=b,n=len(group),**{k:sum(r[k]for r in group)for k in ('lower','safe','both','clear')},
                  min_gap=min(x['gap']for x in group),global_lower=sum(r['whole']<1 for r in group),
                  **{'median_'+k:median(q[k]for q in group)for k in ('base','test','whole','thigh','shank','worst')},
                  nearest_screen=min(abs(x['test']-100) for x in group)))
    seq=[next(t['safe']for t in result if (t['study'],t['body'],t['model'],t['source'])==(27,'F27',g,k))
         for g,k in [('four','S15'),('four','own'),('six','own'),('d','own')]]
    print('F27 / 27     shared-4, own-4, own-6, solid    ',seq)
    require(seq==[31,16,0,0],'F27')
    checks=[]
    for b,goal,limit,kind in [('G31',24,10,'lower'),('Z31',8,0,'safe'),('X31',None,0,'both')]:
        wi={}
        for m in ('six','d'):
            group=[r for r in allrows if (r['study'],r['model'],r['loads'],r['body'],r['arm'])==(31,m,'own',b,'K')]
            require(len(group)==32,'31 primary')
            wi[m]={r['case']for r in group if r[kind]and r['clear']and r['gap']>limit}
        checks.append(dict(body=b,target=kind,min_mm=limit,forecast=goal if goal else 'exploratory',analytical=len(wi['six']),solid=len(wi['d']),
                       common=len(wi['six']&wi['d']),six_only=len(wi['six']-wi['d']),solid_only=len(wi['d']-wi['six']),neither=32-len(wi['six']|wi['d'])))
        print(b,'/ 31   ',kind, '    analytical, solid, overlap     ',len(wi['six']),len(wi['d']),len(wi['six']&wi['d']))
    require([(k['analytical'],k['solid'])for k in checks]==[(32,32),(26,19),(18,12)],'31 audit')
    if writefiles:
        write('32_primary.csv',checks);write('32_pairs.csv',allrows);write('32_summary.csv',result)
    return errors

def getmeta():
    """Recompute operational qualification from exported trajectory summaries."""
    f=DATA/'live33'/'runs.csv'
    rows=read(f if f.exists()else '33_runs.csv')
    db={}
    for r in rows:
        a,c,b,l=[r[q]for q in ('arm','case','body','law')]
        require((a,c,b,l)not in db,'duplicate integration')
        require(float(r['mass_kg'])>7206 and abs(float(r['mass_kg'])-7206.495718438044)<1.e-6,'mass')
        n=int(float(r['steps']));us=int(r['us'])
        conv=(int(r['nonconv'])==0 and (l!='box'or(float(r['residual'])<=1.e-12 and float(r['free_residual'])<=1.e-7)))
        ready=n*us>=2000000 and conv
        complete=float(r['time_s'])>=10-us*2.e-8 and not float(r['invalid'])
        posture=(float(r['min_z'])>=2 and float(r['max_sin_pitch'])<.38 and float(r['min_vx'])>0 and float(r['max_abs_y'])<=1.05)
        speed=abs(float(r['mean_mps'])/5.56-1)<=.03
        valid=complete and posture and speed and not int(r['route'])and conv
        require(valid==(r['comparable']=='True')and ready==(r['two_seconds']=='True'and r['converged']=='True'),r['trial'])
        db[a,c,b,l]=dict(row=r,short=ready,valid=valid,block=int(r['block']))
    require(len(db)==800,'33 expected integrations')
    return db
def replication(writefiles):
    path='33_solid_peaks.csv';meta=getmeta()
    def audited():
        for r in read(path):
            q=meta[r['arm'],r['case'],r['source'],r['law']]['row']
            require(q['load_sha']==r['load_sha']and q['filtered_sha']==r['full_sha'],'33 load lineage')
            require(0<int(r['step'])<=int(r['window'])*1000000//int(r['us']),'step')
            yield r
    db,n,delta=collapse(audited(),'d')
    gaps=free_paths(33)
    rows=[];out=[];tagged={};blockrows=[]
    ids=sorted({(a,c)for a,c,b,l in meta})
    for a,h,t,src,b in sorted({q[:5]for q in db if q[4]!='S15'}):
        batch=[]
        for arm,c in ids:
            if arm!=a:continue
            base=[meta[a,c,'S15',l]for l in ('box','disk')]
            test=[meta[a,c,src,l]for l in ('box','disk')]
            block=base[0]['block']
            key='short'if t==2 else'valid'
            left=all(q[key] for q in base)
            right=all(q[key] for q in test)
            ref=values(db,a,h,t,'S15','S15',c)
            val=values(db,a,h,t,src,b,c)
            require(left==(None not in ref)and right==(None not in val),'missing or extraneous field')
            gap=gaps[a,c,b,t]
            loads='own'if b==src else src
            rec=dict(arm=a,case=c,block=block,hz=h,window=t,body=b,loads=loads,
                     eligible_S=int(left),eligible_load=int(right),observed=int(left and right),**gap)
            if left and right:
                rec.update(metrics(ref,val))
            else:rec.update({k:''for k in metrics([1]*4,[1]*4)})
            rec['joint']=int(bool(rec['observed']and rec['both']and gap['clear']))
            rec.update(cost_ratio='',speed_difference='',energy_ratio='')
            if left and right and t==10:
                def pair(x,k):return sum(float(q['row'][k])for q in x)
                rec.update(cost_ratio=(pair(test,'metabolic_J')/pair(test,'travel_m'))/(pair(base,'metabolic_J')/pair(base,'travel_m')),
                           speed_difference=(pair(test,'mean_mps')-pair(base,'mean_mps'))/2,
                           energy_ratio=pair(test,'metabolic_J')/pair(base,'metabolic_J'))
                prev=tagged[(a,c,5,2,b,loads)]
                require(prev['base']<=rec['base']+1e-7 and prev['test']<=rec['test']+1e-7,'inconsistent running maximum')
            tagged[(a,c,h,t,b,loads)]=rec
            rows.append(rec);batch.append(rec)
        obs=[r for r in batch if r['observed']]
        fields=['base','test','whole','worst','thigh','shank','cost_ratio','speed_difference','energy_ratio']
        summary=dict(arm=a,body=b,loads=loads,window=t,hz=h,planned=len(batch),observed=len(obs),
                     qualified_S=sum(q['eligible_S']for q in batch),qualified_load=sum(q['eligible_load']for q in batch),
                     **{k:sum(q[k]for q in obs)for k in ('lower','safe','both','joint','clear')},
                     whole_lower=sum(q['whole']<1. for q in obs),thigh_lower=sum(q['thigh']<1. for q in obs),shank_lower=sum(q['shank']<1. for q in obs),
                     gap_min=min((q['gap']for q in obs),default=''),max_worst=max((q['worst']for q in obs),default=''),
                     nearest=min((abs(q['test']-100.)for q in obs),default=''))
        for k in fields:
            samples=[q[k]for q in obs if q[k]!='']
            summary['median_'+k]=median(samples)if samples else ''
        for threshold in (95,98,99,100,101,102,105):
            summary['joint_'+str(threshold)]=sum(r['lower']and r['clear']and r['test']<=threshold for r in obs)
        out.append(summary)
        if loads=='own'and h==5 and a=='K':
            for i in range(1,17):
                recs=[r for r in batch if r['block']==i]
                require(len(recs)==4,'one block')
                blockrows.append(dict(body=b,window=t,block=i,planned=len(recs),observed=sum(r['observed']for r in recs),
                   lower=sum(int(r['lower']or 0)for r in recs),joint=sum(r['joint']for r in recs),
                   joint_without=summary['joint']-sum(r['joint']for r in recs)))
            print(f"{b} / 33   {t:2d} s    matched, lower, <=100, joint  ",len(obs),summary['lower'],summary['safe'],summary['joint'])
    transitions=[]
    for b in ('F27','G31','X31','Z31'):
        for a,c in ids:
            if a!='K':continue
            two=tagged[(a,c,5,2,b,'own')];long=tagged[(a,c,5,10,b,'own')]
            fine=tagged.get(('U',c,5,2,b,'own'))
            tf=tagged.get(('U',c,5,10,b,'own'))
            h='miss2'if not two['joint']else 'unmatched'if not long['observed']else 'retained'if long['joint']else 'lost'
            transitions.append(dict(body=b,case=c,block=two['block'],joint2=two['joint'],observed10=long['observed'],
                joint10=long['joint'],transition=h,lower2=two['lower'],lower10=long['lower'],
                test2=two['test'],test10=long['test'],ref2=two['base'],ref10=long['base'],
                u2_pass=fine['joint']if fine else '',u2_test=fine['test']if fine else '',
                u10_pass=tf['joint']if tf else '',u10_observed=tf['observed']if tf else ''))
    if writefiles:
        write('33_cases.csv',rows);write('33_summary.csv',out);write('33_transition.csv',transitions);write('33_blocks.csv',blockrows)
    else:
        packed=list(read('33_cases.csv'))
        require(len(packed)==len(rows),'replication table')
        for actual,expected in zip(rows,packed):
            for k,v in actual.items():
                if isinstance(v,float):same(v,expected[k],k)
                else:require(str(v)==expected[k],k)
    return dict(file=path,method='d',peaks=n,max_MPa=delta)
def run():
    writefiles='--build'in sys.argv and BASE.name=='research'
    errors=early(writefiles)
    errors.append(replication(writefiles))
    if writefiles:write('32_check.csv',errors)
    print('Checked',sum(x['peaks']for x in errors),'peak records. Maximum MPa discrepancy',max(x['max_MPa']for x in errors))
    print('PASS. Arithmetic and pairing only. Separate scripts check continuous load certificates.')
if __name__=='__main__':run()
