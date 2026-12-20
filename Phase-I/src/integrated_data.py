"""Joint performance ledger and sensitivity surface for the offline laboratory."""
from common import *
from lab_data import pack
from validation_data import refresh
def atom(x):
    if x=='True':return True
    if x=='False':return False
    if x=='':return None
    try:return float(x)
    except ValueError:return x
def records(p):
    return [{k:atom(v) for k,v in row.items()}for row in readtab(RES/p)]
def refinements(info,fields):
    root=RES/'refine'
    cells=[];runs=[]
    for key in ['refine','fill_p']:
        cells.extend(records(key+'/cells.csv'));runs.extend(records(key+'/runs.csv'))
    assert len(cells)==198 and len(runs)==528
    assert len(set(v['trial']for v in runs))==528
    traces=[];series=[];start=0
    for row in runs:
        if row['mode']!='local':continue
        source=root if (root/'runs'/row['trial']).exists()else RES/'fill_p'
        z=np.load(source/'runs'/row['trial']/'sample.npz')
        t=z['time'];n=len(t)
        assert len(t)==len(z['stress']) and np.all(np.isfinite(t)) and np.allclose(np.diff(t),.005,atol=1e-9)
        s=z['stress'].max(1)
        assert s.max()<=row['peak']+1e-6
        values=np.c_[t,s,z['trunk'][:,2],(z['grf'][:,2]+z['grf'][:,7])/(row['mass_kg']*9.81)]
        assert np.isfinite(values).all()
        series.append(values)
        traces.append(dict(trial=row['trial'],case=row['case'],body=row['body'],us=row['us'],contact=row['contact'],offset=start,count=n))
        start+=n
    assert len(traces)==264
    seq=np.concatenate(series)
    fields['refTime']=seq[:,0].astype('<f8')
    fields['refTrace']=seq[:,1:].astype('<f4')
    info['refine']=dict(cells=cells,runs=runs,traces=traces,summary=readj(root/'summary.json'),
        counts=records('refined_pairs/counts.csv'),changes=records('refined_pairs/effects.csv'),
        full=readj(RES/'refined_pairs/summary.json'),edge=records('edge_summary/cells.csv'),edgeDiff=records('edge_summary/differences.csv'))
    writej(LOG/'refine_traces.json',dict(samples=len(seq),traces=len(traces),dtype='float32',absolute_error=np.abs(fields['refTrace']-seq[:,1:]).max(axis=0)))
def main():
    results=records('final_cross/joint.csv')
    central=records('final_cross/paired.csv')
    trial=records('joint_check/paired.csv')
    cases=records('joint_check/cases.csv')
    heads=records('final_cross/heads.csv')
    groups=records('final_cross/joint_summary.csv')
    effects=records('microeffect/effects.csv')
    summary=readj(RES/'opening/summary.json')
    means=records('microeffect/means.csv')
    check=records('joint_check/jaw_metrics.csv')
    assert len(central)==300 and len(results)==560 and len(heads)==28
    assert len(trial)==256 and len(cases)==64
    def key(r):return r['key']+'_'+r['case']+'_'+r['control']
    ref={key(r):r for r in central}
    for r in results:
        target=ref[r['representative']+'_'+r['case']+'_'+r['control']]
        assert r['peak']==target['peak'] and r['strict']==target['strict']
    z=np.load(RES/'opening/matrix.npz')
    cols=['strain','cap','h0','t2','probability','raw','adjusted','margin','above']
    fields={k:z[k]for k in cols}
    links={r['case']:r for r in cases};leaders={r['key']:r for r in heads}
    info=dict(joint={key(r):r for r in results},records=ref,trials={key(r):r for r in trial},cases=links,
       morphology=leaders,heads=list(leaders),legs=list(dict.fromkeys(r['leg']for r in results)),means=means,effects=effects,check=check,groups=groups,
       candidate='RC3B-T2',clearance=summary,replicates=readj(RES/'microeffect/summary.json'),stats=records('joint_check/summary.csv'))
    # Do not propagate obsolete comparison flags from original GaitSym solver runs.
    tag='solver_review/analysis/'
    def fix(data,source):
        items={}
        for r in records(tag+source+'.csv'):
            x=data[key(r)]
            for field in ['disk_speed','disk_published','disk_local','disk_end','hash']:
                if field in x:r[field]=x[field]
            r['stress_ok']=r['disk_stress_ok']and r['box_stress_ok']
            if source=='joint_check':assert all(r[m] is not None for m in ['disk_model','box_model'])
            items[key(r)]=r
        return items
    replay=fix(ref,'final_cross')
    paired=fix(info['trials'],'joint_check')
    expanded=records(tag+'joint.csv')
    for r in expanded:
        r['leg'],r['head']=r['key'].split('-')
        rep=replay[r['representative']+'_'+r['case']+'_'+r['control']]
        assert r['strict']==rep['strict'] and r['peak']==rep['peak']
    groups2=[];stats=[]
    for arm in 'PQ':
        for c in ['S4','G19']:
            rows=[r for r in expanded if r['arm']==arm and r['control']==c]
            groups2.append(dict(arm=arm,control=c,n=len(rows),**{k:sum(r[k]for r in rows)for k in ['comparable','strict','front','allowed','joint_strict']}))
            for k in ['Stan-H0','RC3B-T2']:
                g=[r for r in paired.values()if r['arm']==arm and r['control']==c and r['key']==k]
                count=dict(key=k,arm=arm,control=c,strict=sum(x['strict']for x in g),n=len(g))
                assert len(g)==32
                if k!='Stan-H0':
                    pairs=[(x,paired['Stan-H0_'+x['case']+'_'+c])for x in g]
                    ok=[(x,b)for x,b in pairs if x['comparable']and b['comparable']]
                    count['common']=len(ok)
                    for f,cat in [('cost','cost_lower'),('model','model_lower'),('cap','both_peaks_lower')]:
                        count[cat]=sum(all(x[t+'_'+f]<b[t+'_'+f]for t in ['box','disk'])for x,b in ok)
                    count['all_lower']=sum(all(x[t+'_'+f]<b[t+'_'+f]for t in ['box','disk']for f in ['cap','cost','model'])for x,b in ok)
                stats.append(count)
    info['patch']=dict(joint={key(r):r for r in expanded},records=replay,trials=paired,groups=groups2,stats=stats)
    refinements(info,fields)
    record=pack('panel_integrated',fields,info)
    writej(RES/'joint_check/lab.json',record);refresh()
if __name__=='__main__':main()
