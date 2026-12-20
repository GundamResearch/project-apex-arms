"""All eight patched executables must reproduce earlier diagnostics when write-back is off."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from box_review import *
import box_other as ext
def selection():
    use={}
    for j in ext.plan('extra'):
        st=j['study']
        if st not in ['hip','attitude','couple','world']:continue
        if st in ['hip','attitude'] and '/check/' not in j['origin']:continue
        if st in ['couple','world'] and '/free/' not in j['origin']:continue
        name=st if st in ['couple','world']else st+'_'+('balanced'if 'balanced'in j['origin']else 'original')
        use.setdefault(name,j)
    for j in index('main'):
        if j['study']=='joint_check'and '/ode/'in j['origin']:
            use.setdefault(j['origin'].split('_')[-1],j)
    assert sorted(use)==sorted(q.stem for q in ENG.glob('*.exe')),use
    jobs=list(use.values())+[j for j in ext.plan('nodes')if '_source_'in j['origin']]
    for i,j in enumerate(jobs):j['idx']=i+1
    return jobs
def test(j):
    v=inputs(j)if j['study']=='joint_check'else ext.prepare(j)
    v['force_trace']=j['study']!='joint_check'
    r=run(j,OUT/'passive',v,True)
    assert r['repairs']==j['old_warnings']
    old=v['summary']
    if j['study']in ['attitude','hip']:
        for a,b in [('distance','travel_m'),('work','mechanical_J'),('metabolic','metabolic_J')]:
            assert old[a]==r[b]
    if j['study']=='foot_nodes':
        with np.load(RES/j['origin']/'sample.npz')as orig,np.load(OUT/'passive'/j['origin']/'trace.npz')as fresh:
            assert np.array_equal(orig['trunk'],fresh['states'][:,list(fresh['bodies']).index('Trunk'),:7])
            for field in ['time','stress','grf']:assert np.array_equal(orig[field],fresh[field])
    if j['study']in ['world','couple','hip','attitude']:
        with np.load(RES/j['origin']/'trace.npz')as orig,np.load(OUT/'passive'/j['origin']/'trace.npz')as fresh:
            for field in ['time','states','energy','stress','grf']:assert np.array_equal(orig[field],fresh[field])
    assert abs(r['peak_MPa']-r['old_peak'])<1e-8
    print(v['exe'].stem,j['origin'],r['steps'],r['repairs'],flush=True)
    return dict(**r,engine=v['exe'].stem)
if __name__=='__main__':
    fb.set_reference()
    execute('passive',selection(),3,test)
