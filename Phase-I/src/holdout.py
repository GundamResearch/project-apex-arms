"""Holdout tasks never feed selection. Counts are conditional on the stage-II pool, not species frequencies."""
from dynamics import *
from dual import loadset,MODES
PTH=RES/'holdout'
def calculate_loads(A,q):
    ref=np.load(RES/'transfer.npz')
    c=ref['coeff']
    peaks={}; stats=[]
    probe=ref['work_indices'][:5]
    for code,period in [('4','train'),('4','late'),('5','all')]:
        for mode in MODES:
            raw=loadset(mode,code,period)
            cloud,cstat=support_cloud(load=raw)
            loads=support(c,cloud)
            # Compare with an independent per-pixel calculation for a sample of designs.
            errors=[]
            for i in probe:
                vals=[]
                for j,(n,L) in enumerate(zip(BONES,raw)):
                    zi=REFS[n];d=j%3;s=A[0,i]
                    mats=L*[s**3,s**4*q['armL'][d][i],s**4*q['armL'][d][i]]
                    dims=s*np.array([q['ax'][d][i],q['ay'][d][i]])
                    pts=np.array(zi['xy'])*dims
                    y=independent_section(pts,zi['pixel_area']*dims.prod(),mats)
                    vals.append(abs(y).max()*1e-6)
                errors.append(abs(np.array(vals)-loads[i]).max())
            diff=0 if (mode,period)!=('published','train') else abs(loads-ref['peak']).max()
            assert diff<1.e-6 and max(errors)<1e-7
            key=mode+'_'+period
            peaks[key]=loads
            stats.append(dict(name=key,samples=len(raw[0]),ref_peak=loads[0].max(),max_error=max(errors),early_match=diff,
                             checks=len(probe),extremes=sum(d['extreme'] for d in cstat)))
            print(key,round(loads[0].max(),4),'MPa',max(errors),flush=True)
    np.savez_compressed(PTH/'loads.npz',**peaks)
    table(PTH/'load_audit.csv',stats)
    return peaks
def main():
    PTH.mkdir(exist_ok=True)
    t=time.perf_counter()
    A,names,q,peak,costs=inputs();n=len(names)
    primary=np.load(RES/'dynamic.npz')
    mask={a:np.char.startswith(names,a) for a in ['F','O','FE','FR','OE','OR']}
    shortlist=[int(v['index']) for v in readtab(RES/'ode_selection.csv')]
    leaders=[np.flatnonzero(names==r['best_id'])[0] for r in readj(RES/'dynamics.json')['groups'][:2]]
    rows=[];report=[];details=[];collects={};counts={};same=np.ones(n,dtype=bool)
    with Meter('holdouts',.20) as mon:
        mon.stage='clouds'
        pk=(dict(np.load(PTH/'loads.npz')) if '--reuse' in sys.argv else calculate_loads(A,q))
        mon.stage='tasks'
        for k in ['published_train','local_train','published_late','local_late']:
            load=pk[k].max(1)
            all_valid=np.ones(n,dtype=bool);all_strict=np.ones(n,dtype=bool);all_five=np.ones(n,dtype=bool)
            pairtests=0
            for scene,props in SCENARIOS.items():
                c=constants(A,q,load,costs,scene=props)
                y,ok=quantify(c,1024)
                assert np.isfinite(y).all()
                z=ratios(y);floor=z.min(0)
                strict=(floor>=1.)&(z.max(0)>=1.05)&ok&ok[0]
                relax=(floor>=.95)&(z.max(0)>=1.05)&ok&ok[0]
                if k=='published_train' and scene=='level':
                    assert abs(y-primary['Y']).max()<1.e-5 and np.all(strict==primary['strict'])
                if ok[0]:
                    all_strict&=strict;all_five&=relax;pairtests+=1
                all_valid&=ok
                for a,m in mask.items():
                    rows.append(dict(frame=k,scene=scene,arm=a,N=int(m.sum()),baseline_ok=bool(ok[0]),feasible=int((ok&m).sum()),
                                     strict=int((m&strict).sum()) if ok[0] else '',within5=int((m&relax).sum()) if ok[0] else '',
                                     held_strict=int((m&primary['strict']&strict).sum()) if ok[0] else ''))
                for i in set([0]+leaders+shortlist):
                    details.append(dict(frame=k,scene=scene,id=names[i],ok=ok[i],ref_ok=ok[0],strict=strict[i] if ok[0] else '',
                        floor=floor[i] if ok[i] and ok[0] else '',**dict(zip(METRICS,y[:,i]))))
                collects[k+'_'+scene+'_Y']=y;collects[k+'_'+scene+'_ok']=ok
                print(k,scene,'base',ok[0],'strict',strict.sum() if ok[0] else 'n/a','valid',int(ok[1:].sum()),flush=True)
            assert pairtests>0
            collects[k+'_strict']=all_strict;collects[k+'_valid']=all_valid;collects[k+'_within5']=all_five
            same&=all_strict
            for a,m in mask.items():
                report.append(dict(frame=k,arm=a,reference_valid_tasks=pairtests,valid_all=int((all_valid&m).sum()),
                       strict_on_paired=int((all_strict&m).sum()),within5_on_paired=int((all_five&m).sum()),strict_and_valid_all=int((all_strict&all_valid&m).sum())))
        mon.stage='comparison'
        intersection={a:int((m&same).sum()) for a,m in mask.items()}
        # The later histories test loads only. Kinematics of work are deliberately held unchanged.
        allpass=intersection.copy()
        allv=np.logical_and.reduce([collects[k+'_valid'] for k in ['published_train','local_train','published_late','local_late']])
        allpass={a:int((m&same&allv).sum()) for a,m in mask.items()}
        collects['intersection']=same;collects['all_valid']=allv
        np.savez_compressed(PTH/'metrics.npz',names=names,**collects)
        table(PTH/'scenarios.csv',rows);table(PTH/'summary.csv',report);table(PTH/'finalists.csv',details)
        summary=dict(candidates=n-1,conditions=len(SCENARIOS)*4,entries=(n-1)*len(SCENARIOS)*4,intersection_on_ref_valid=intersection,
                     strict_common_and_valid_all=allpass,all_selected=[str(names[i]) for i in shortlist if same[i] and allv[i]],elapsed_s=time.perf_counter()-t)
        writej(PTH/'overall.json',summary)
        print(summary);checkpoint('holdouts',**summary)
if __name__=='__main__':main()
