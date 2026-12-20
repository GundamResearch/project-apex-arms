"""Freeze the factorial validation panel before joint perturbations. No adaptive stopping.
GaitSym runs from exactly the same open-loop template and muscle stress in each block.
"""
from prototypes import designs
from challenges import *
from robust_trials import solutions
from scipy.stats import qmc
from ode import lens0
from monitor import Meter
from argparse import ArgumentParser
OUT=RES/'factorial'
SEEDS=[621391,621392,621393,621394]
SCALE=dict(traction=.025,strength=.005,clock_factor=.002,soil=.02,grade=.005,crossgrade=.005,tensor_fraction=.25)
def panel():
    legs=animals();legs['NR30']=solutions()['NR30']
    heads={'H0':(X0,{})}|designs()
    pool={};cards=[]
    for leg,(l,opts) in legs.items():
        for head,(a,_) in heads.items():
            v=a.copy();v[19:22]=l[19:22];v[27:30]=l[27:30]
            k=leg+'-'+head
            z=evaluate(v,detail=True);u=evaluate(l,detail=True)
            assert z['feasible']>=1 and np.max(np.abs(np.array(z['area'])-u['area']))<1.e-9
            assert abs(z['shape']['mass']-M0)<1e-6
            assert np.isclose(z['bite'],evaluate(a,detail=True)['bite'],rtol=1e-10,atol=1e-7)
            if head=='H0':assert np.array_equal(v,l)
            if leg=='F20' and head!='H0':assert np.array_equal(v,a)
            assert abs(np.dot(K[5:8],v[19:22]-1))<1e-7
            pool[k]=(v,opts)
            cards.append(dict(key=k,leg=leg,head=head,kg=z['shape']['mass'],yaw=z['yaw'],bite_proxy=z['bite'],reach=z['reach'],
                close_s=z['close_s'],neck=z['neck'],feasible=z['feasible'],area='|'.join(map(str,z['area'])),profile=opts.get('bitmap_file','Stan')))
    assert len(np.unique([a for a,o in pool.values()],axis=0))==16
    return pool,cards
def cases():
    lo={};records=[]
    for name,mu in [('P',.85),('Q',1.)]:
        case_id=name+'00'
        lo[case_id]=dict(traction=mu)
        records.append(dict(case=case_id,arm=name,replicate=-1,seed=-1,anchor=True,traction=mu,strength=1.,clock_factor=1.,soil=1.,grade=0.,crossgrade=0.,tensor_fraction=.5))
    loc=dict(traction=.85,strength=1.,clock_factor=1.,soil=1.,grade=0.,crossgrade=0.,tensor_fraction=.5)
    for block,seed in enumerate(SEEDS):
        samples=qmc.Sobol(7,seed=seed,scramble=True).random_base2(3)
        for i,point in enumerate(samples):
            for name,mu in [('P',.85),('Q',1.)]:
                instance=name+'%02d'%(block*8+i+1)
                kw={k:(mu if k=='traction' else loc[k])+width*(2.*float(x)-1.) for (k,width),x in zip(SCALE.items(),point)}
                lo[instance]=kw
                records.append(dict(case=instance,arm=name,replicate=block,seed=seed,anchor=False,**kw))
    return lo,records
def plan():
    OUT.mkdir(exist_ok=True)
    pool,cards=panel()
    lo,records=cases()
    table(OUT/'cases.csv',records);table(OUT/'morphologies.csv',cards)
    protocol=dict(design=pool,perturbations=lo,case_order=list(lo),design_order=list(pool),seeds=SEEDS,
        conditions=len(lo),projections=list(MODES),contact=['box','disk'],target_s=10.,diagnostic_MPa=400.,acceptance_MPa=100.,
        speed_target_mps=5.56,speed_max_relative_delta=.03,arms={'P':.85,'Q':1.},
        scenarios=sha(OUT/'cases.csv'),shapes=sha(OUT/'morphologies.csv'),
        analysis_plan=sha(ROOT/'docs/交叉留出.md'),
        executable={c+'_'+m:sha(ROOT/'third_party'/(('route_' if c=='box' else 'cone_')+m+'.exe')) for c in ['box','disk'] for m in MODES})
    path=OUT/'protocol.json'
    if path.exists():assert readj(path)==json.loads(json.dumps(protocol,default=pyval))
    writej(path,protocol)
    print('Panel',len(lo),len(pool),sha(path),flush=True)
    return pool,lo,records
def combine(rs,records):
    tabs={r['case']:r for r in records};z=[]
    for i in range(0,len(rs),4):
        p,l,d,e=rs[i:i+4];key,id,_,_=p['tag'].split('_');leg,head=key.split('-')
        assert e['tag']==key+'_'+id+'_disk_local'
        block=tabs[id]
        one={}
        for a,b,fr in [(p,l,'box'),(d,e,'disk')]:
            done=all(q['completed'] and q['upright'] and not q['route_samples'] and not q.get('cone_nonconv',0) for q in [a,b])
            if a['completed'] and b['completed']:assert abs(a['travel_m']-b['travel_m'])<1.e-8
            speed=all(abs(q['mean_mps']/5.56-1.)<=.03 for q in (a,b))
            one.update({fr+'_valid':done,fr+'_speed':b['mean_mps'],fr+'_published':a['peak_MPa'],fr+'_local':b['peak_MPa'],
               fr+'_cap':max(a['peak_MPa'],b['peak_MPa']),fr+'_cost':b['mechanical_COT'],fr+'_end':min(a['time_s'],b['time_s']),
               fr+'_stress_ok':a['pass'] and b['pass'],fr+'_matched':speed,fr+'_pass':a['pass'] and b['pass'] and speed})
        z.append(dict(key=key,leg=leg,head=head,case=id,arm=block['arm'],anchor=block['anchor'],replicate=block['replicate'],
          nonconv=d['cone_nonconv']+e['cone_nonconv'],**one,complete=one['box_valid'] and one['disk_valid'],matched=one['box_matched'] and one['disk_matched'],
          stress_ok=one['box_stress_ok'] and one['disk_stress_ok'],qualified=one['box_pass'] and one['disk_pass'],peak=max(one['box_cap'],one['disk_cap'])))
    return z
def collect_stats(rows):
    ag=[]
    index={(r['key'],r['case']):r for r in rows}
    for key in sorted(set(r['key'] for r in rows)):
        leg,head=key.split('-')
        for arm in 'PQ':
            q=[r for r in rows if not r['anchor'] and r['key']==key and r['arm']==arm]
            assert len(q)==32
            s=dict(key=key,leg=leg,head=head,arm=arm,n=len(q))
            for col in ['box_valid','disk_valid','complete','matched','box_stress_ok','disk_stress_ok','box_pass','disk_pass','stress_ok','qualified']:
                s[col]=sum(int(r[col]) for r in q)
            complete=[r for r in q if r['complete'] and r['matched']]
            if complete:s['peak_median_complete_mps_matched']=np.median([r['peak'] for r in complete])
            else:s['peak_median_complete_mps_matched']=''
            for j in range(4):
                s['block%d'%j]=sum(r['qualified'] for r in q if r['replicate']==j)
            ref=[index[('Stan-H0',r['case'])] for r in q]
            keep=[(a,b) for a,b in zip(ref,q) if a['complete'] and b['complete'] and a['matched'] and b['matched']]
            s['common_speed_valid']=len(keep)
            s['head_to_head_peak_lower']=sum(b['peak']<a['peak'] for a,b in keep)
            s['head_to_head_both_cost_lower']=sum(all(b[c+'_cost']<a[c+'_cost'] for c in ['box','disk']) for a,b in keep)
            s['joint_lower_and_pass']=sum(b['qualified'] and b['peak']<a['peak'] and all(b[c+'_cost']<a[c+'_cost'] for c in ['box','disk']) for a,b in keep)
            ag.append(s)
    return ag
def main():
    parser=ArgumentParser()
    parser.add_argument('--plan',action='store_true');parser.add_argument('--threads',type=int,default=16)
    args=parser.parse_args()
    start=time.perf_counter()
    pool,lo,records=plan()
    if args.plan:
        checkpoint('factorial_locked',sha=sha(OUT/'protocol.json'),cases=len(lo),variants=len(pool))
        return
    lens0('4')
    saved=[]
    with Meter('factorial',.65) as mon:
        for segment in range(5):
            batch=records[:2] if segment==0 else [s for s in records if s['replicate']==segment-1]
            jobs=[];mon.stage='anchor' if segment==0 else 'sobol%d'%segment
            for v in batch:
                id=v['case']
                for key,(a,opt) in pool.items():
                    for c in ['box','disk']:
                        for m in MODES:
                            tag='_'.join([key,id,c,m])
                            cfg={**opt,**lo[id],'solver':m,'contact_model':c,'threshold':400.}
                            jobs.append((a,tag,OUT/'ode',10.,50 if segment==0 else 0,cfg))
            rows=group_jobs(jobs,OUT/f'block{segment}.csv',args.threads)
            z=combine(rows,records)
            table(OUT/f'set{segment}.csv',z)
            checkpoint('factorial_part',block=segment,n=len(rows),sets=len(z),t=time.perf_counter()-start)
            saved.extend(rows)
    table(OUT/'runs.csv',saved,keys=list(dict.fromkeys(k for d in saved for k in d)))
    pairs=combine(saved,records)
    table(OUT/'paired.csv',pairs)
    stats=collect_stats(pairs);table(OUT/'summary.csv',stats)
    state=dict(n=len(saved),steps=int(sum(r['steps'] for r in saved)),sets=len(pairs),minutes=(time.perf_counter()-start)/60,
            anchors=32,joint_sets=len(pairs)-32,passed=sum(r['qualified'] for r in pairs if not r['anchor']),
            nonconv=sum(r['nonconv']>0 for r in pairs),protocol=sha(OUT/'protocol.json'))
    writej(OUT/'summary.json',state);checkpoint('factorial',**state);print(state)
if __name__=='__main__':main()
